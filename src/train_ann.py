"""Huấn luyện & đánh giá mô hình ANN (MLP) phân loại nhị phân khối u não MRI.
Các điểm cần chú ý trong model này:
- Dùng TensorFlow 2.x / Keras API.
- Đọc ảnh theo batch bằng `tf.data` từ `data/processed/{train,val,test}`.
- Chuẩn hóa pixel về [0, 1] trong pipeline nạp dữ liệu (đồng bộ 100% với `app/streamlit_app.py`).
- Tách riêng tập `val` để theo dõi EarlyStopping / ModelCheckpoint / ReduceLROnPlateau, chống rò rỉ tập `test`.
- Giảm chiều đầu vào trước `Flatten` bằng `AveragePooling2D` (không thêm trọng số tích chập) kết hợp
  `BatchNormalization`, `Dropout`, `L2` và `class_weight` cân bằng lớp.
- Tự động xuất trọng số `.keras` vào `models/` và đầy đủ kết quả thực nghiệm (metrics, FPS, learning curves,
  confusion matrix, ROC curve, phân tích lỗi theo 4 lớp gốc và ảnh TP/TN/FP/FN) vào `results/ann/`.

Chạy từ thư mục gốc dự án:
    python src/train_ann.py
    python src/train_ann.py --epochs 30 --batch-size 32 --hidden-units 256 128
    python src/train_ann.py --grid-search
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tensorflow import keras
from tensorflow.keras import layers, regularizers

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = (
    CURRENT_FILE.parent.parent
    if CURRENT_FILE.parent.name == "src"
    else CURRENT_FILE.parent
)

CLASS_NAMES = ["no_tumor", "tumor"]  # Cố định: 0 = no_tumor, 1 = tumor
RAW_CLASS_PREFIXES = ("glioma", "meningioma", "pituitary", "notumor")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

ACCENT_PURPLE = "#5B4B8A"
ACCENT_CORAL = "#D9534F"
ACCENT_TEAL = "#3B8260"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def configure_gpu_memory_growth() -> list[str]:
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass
    return [g.name for g in gpus]


def count_split_classes(split_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for cls_name in CLASS_NAMES:
        cls_dir = split_dir / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Thiếu thư mục lớp: {cls_dir}")
        counts[cls_name] = sum(
            1 for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    return counts


def compute_balanced_class_weight(counts: dict[str, int]) -> dict[int, float]:
    n0 = counts["no_tumor"]
    n1 = counts["tumor"]
    total = n0 + n1
    if n0 == 0 or n1 == 0:
        return {0: 1.0, 1: 1.0}
    return {
        0: round(total / (2.0 * n0), 4),
        1: round(total / (2.0 * n1), 4),
    }


def make_dataset(
    split_dir: Path,
    img_size: int,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> tuple[tf.data.Dataset, list[str]]:
    """Tạo tf.data.Dataset chuẩn hóa về RGB float32 trong [0, 1]."""
    raw_ds = tf.keras.utils.image_dataset_from_directory(
        str(split_dir),
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        color_mode="rgb",
        batch_size=batch_size,
        image_size=(img_size, img_size),
        shuffle=shuffle,
        seed=seed if shuffle else None,
    )
    file_paths = list(raw_ds.file_paths)

    autotune = tf.data.AUTOTUNE
    ds = raw_ds.map(
        lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
        num_parallel_calls=autotune,
    )
    ds = ds.prefetch(autotune)
    return ds, file_paths


def build_ann_model(
    img_size: int = 224,
    pool_size: int = 4,
    hidden_units: tuple[int, ...] = (256, 128),
    dropout: float = 0.35,
    l2_reg: float = 1e-4,
    learning_rate: float = 1e-3,
    name: str = "ann_binary",
) -> keras.Model:
    """Xây dựng mô hình ANN (MLP) nhận đầu vào RGB float32 [0, 1] kích thước (img_size, img_size, 3)."""
    inputs = keras.Input(shape=(img_size, img_size, 3), name="input_rgb_0_1")
    x = inputs

    if pool_size > 1:
        x = layers.AveragePooling2D(
            pool_size=(pool_size, pool_size),
            strides=(pool_size, pool_size),
            name=f"avg_pool_{pool_size}x{pool_size}",
        )(x)

    x = layers.Flatten(name="flatten")(x)

    reg = regularizers.l2(l2_reg) if l2_reg > 0 else None
    for idx, units in enumerate(hidden_units, start=1):
        x = layers.Dense(
            units,
            use_bias=False,
            kernel_regularizer=reg,
            name=f"dense_{idx}_{units}",
        )(x)
        x = layers.BatchNormalization(name=f"bn_{idx}")(x)
        x = layers.Activation("relu", name=f"relu_{idx}")(x)
        if dropout > 0:
            x = layers.Dropout(dropout, name=f"dropout_{idx}")(x)

    outputs = layers.Dense(1, activation="sigmoid", name="tumor_prob")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name=name)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def infer_raw_class_from_filename(path_str: str) -> str:
    stem = Path(path_str).stem.lower()
    for prefix in RAW_CLASS_PREFIXES:
        if stem.startswith(prefix):
            return prefix
    return "unknown"


def benchmark_inference(
    model: keras.Model,
    test_ds: tf.data.Dataset,
    img_size: int,
    single_runs: int = 30,
) -> dict[str, float]:
    """Đo tốc độ suy luận cả dạng ảnh đơn lẻ (giống demo Streamlit) và theo batch."""
    dummy = np.zeros((1, img_size, img_size, 3), dtype=np.float32)
    # Warm-up
    _ = model(dummy, training=False)

    t0 = time.perf_counter()
    for _ in range(single_runs):
        _ = model(dummy, training=False)
    single_ms = (time.perf_counter() - t0) * 1000.0 / single_runs
    single_fps = 1000.0 / single_ms if single_ms > 0 else 0.0

    # Batch inference trên toàn bộ tập test
    n_samples = 0
    t_b0 = time.perf_counter()
    for bx, _ in test_ds:
        _ = model(bx, training=False)
        n_samples += int(bx.shape[0])
    batch_total_s = time.perf_counter() - t_b0
    batch_ms_per_img = (batch_total_s * 1000.0 / n_samples) if n_samples > 0 else 0.0
    batch_fps = (n_samples / batch_total_s) if batch_total_s > 0 else 0.0

    return {
        "single_image_ms": round(single_ms, 2),
        "single_image_fps": round(single_fps, 1),
        "batch_ms_per_image": round(batch_ms_per_img, 2),
        "batch_fps": round(batch_fps, 1),
    }


def save_learning_curves(history_df: pd.DataFrame, out_path: Path) -> None:
    epochs = np.arange(1, len(history_df) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), facecolor="white")

    # Loss
    ax1.plot(epochs, history_df["loss"], label="Train Loss", color=ACCENT_PURPLE, lw=2)
    ax1.plot(epochs, history_df["val_loss"], label="Val Loss", color=ACCENT_CORAL, lw=2, ls="--")
    best_ep = int(history_df["val_loss"].idxmin()) + 1
    best_vl = float(history_df["val_loss"].min())
    ax1.scatter([best_ep], [best_vl], color=ACCENT_CORAL, zorder=5, label=f"Best Val (ep {best_ep})")
    ax1.set_title("Loss theo Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Binary Cross-Entropy")
    ax1.grid(True, alpha=0.25)
    ax1.legend()

    # Accuracy
    ax2.plot(epochs, history_df["accuracy"], label="Train Acc", color=ACCENT_PURPLE, lw=2)
    ax2.plot(epochs, history_df["val_accuracy"], label="Val Acc", color=ACCENT_TEAL, lw=2, ls="--")
    ax2.set_title("Accuracy theo Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.0, 1.02)
    ax2.grid(True, alpha=0.25)
    ax2.legend()

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_confusion_matrix_plot(cm: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.6), facecolor="white")
    im = ax.imshow(cm, interpolation="nearest", cmap="Purples")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_labels = ["No Tumor (0)", "Tumor (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(tick_labels)
    ax.set_yticklabels(tick_labels)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    ax.set_title("Confusion Matrix — ANN (Tập Test)")

    total = cm.sum()
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            cnt = int(cm[i, j])
            pct = cnt / total * 100.0 if total > 0 else 0.0
            color = "white" if cnt > thresh else "#1F1D2B"
            ax.text(j, i, f"{cnt}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_roc_curve_plot(y_true: np.ndarray, y_prob: np.ndarray, auc_val: float, out_path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5.4, 4.6), facecolor="white")
    ax.plot(fpr, tpr, color=ACCENT_PURPLE, lw=2.2, label=f"ANN (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="#888888", lw=1.2, ls="--", label="Random (0.50)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("Đường cong ROC — ANN (Tập Test)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_qualitative_grid(df_preds: pd.DataFrame, out_path: Path, per_group: int = 4) -> None:
    """Xuất lưới ảnh minh họa TP, TN, FP, FN phục vụ phân tích lỗi định tính (Mục 2.3)."""
    groups = [
        ("TP (Đúng: Tumor)", df_preds[(df_preds["y_true"] == 1) & (df_preds["y_pred"] == 1)].sort_values("y_prob", ascending=False)),
        ("TN (Đúng: No Tumor)", df_preds[(df_preds["y_true"] == 0) & (df_preds["y_pred"] == 0)].sort_values("y_prob", ascending=True)),
        ("FP (Sai: Báo nhầm Tumor)", df_preds[(df_preds["y_true"] == 0) & (df_preds["y_pred"] == 1)].sort_values("y_prob", ascending=False)),
        ("FN (Sai: Bỏ sót Tumor)", df_preds[(df_preds["y_true"] == 1) & (df_preds["y_pred"] == 0)].sort_values("y_prob", ascending=True)),
    ]

    fig, axes = plt.subplots(4, per_group, figsize=(per_group * 2.8, 11.2), facecolor="white")
    for row_idx, (group_title, sub_df) in enumerate(groups):
        for col_idx in range(per_group):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx < len(sub_df):
                rec = sub_df.iloc[col_idx]
                raw_bytes = np.fromfile(str(rec["file_path"]), dtype=np.uint8)
                bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
                if bgr is not None:
                    ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                ax.set_title(
                    f"{rec['raw_class']} | P(u)={rec['y_prob']:.2f}",
                    fontsize=8.5,
                    color=ACCENT_TEAL if rec["correct"] else ACCENT_CORAL,
                )
            elif col_idx == 0:
                ax.text(0.5, 0.5, "Không có mẫu", ha="center", va="center", fontsize=9, color="#666")
        axes[row_idx, 0].text(
            -0.12,
            0.5,
            group_title,
            transform=axes[row_idx, 0].transAxes,
            rotation=90,
            va="center",
            ha="right",
            fontsize=9.5,
            fontweight="bold",
            color="#1F1D2B",
        )

    fig.suptitle("Phân tích định tính dự đoán ANN trên tập Test (TP / TN / FP / FN)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def evaluate_and_export(
    model: keras.Model,
    test_ds: tf.data.Dataset,
    test_file_paths: list[str],
    history_df: pd.DataFrame,
    results_dir: Path,
    img_size: int,
    threshold: float,
    train_seconds: float,
    config: dict,
) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)

    # Thu thập nhãn thực tế & xác suất dự đoán theo đúng thứ tự file_paths (test_ds không shuffle)
    y_true_list = []
    y_prob_list = []
    for bx, by in test_ds:
        probs = model.predict(bx, verbose=0).reshape(-1)
        y_true_list.append(by.numpy().reshape(-1))
        y_prob_list.append(probs)

    y_true = np.concatenate(y_true_list).astype(int)
    y_prob = np.concatenate(y_prob_list).astype(np.float32)
    y_pred = (y_prob >= threshold).astype(int)

    eval_res = model.evaluate(test_ds, verbose=0, return_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    try:
        auc_val = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc_val = float("nan")

    speed = benchmark_inference(model, test_ds, img_size=img_size)

    # Bảng dự đoán chi tiết & phân tích theo 4 lớp gốc
    df_preds = pd.DataFrame(
        {
            "file_path": test_file_paths,
            "filename": [Path(p).name for p in test_file_paths],
            "raw_class": [infer_raw_class_from_filename(p) for p in test_file_paths],
            "y_true": y_true,
            "y_prob": np.round(y_prob, 6),
            "y_pred": y_pred,
            "correct": y_true == y_pred,
        }
    )
    df_preds.to_csv(results_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    per_raw_class = {}
    for rc, grp in df_preds.groupby("raw_class"):
        n_tot = int(len(grp))
        n_ok = int(grp["correct"].sum())
        per_raw_class[rc] = {
            "total": n_tot,
            "correct": n_ok,
            "errors": n_tot - n_ok,
            "accuracy": round(n_ok / n_tot, 4) if n_tot > 0 else 0.0,
        }

    # Xuất biểu đồ
    history_df.to_csv(results_dir / "history.csv", index=False, encoding="utf-8-sig")
    save_learning_curves(history_df, results_dir / "learning_curves.png")
    save_confusion_matrix_plot(cm, results_dir / "confusion_matrix.png")
    if not np.isnan(auc_val):
        save_roc_curve_plot(y_true, y_prob, auc_val, results_dir / "roc_curve.png")
    save_qualitative_grid(df_preds, results_dir / "predictions_sample.png")

    report_dict = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )

    metrics = {
        "model_name": model.name,
        "total_params": int(model.count_params()),
        "config": config,
        "training": {
            "epochs_ran": int(len(history_df)),
            "best_epoch": int(history_df["val_loss"].idxmin()) + 1,
            "best_val_loss": round(float(history_df["val_loss"].min()), 4),
            "best_val_accuracy": round(float(history_df["val_accuracy"].max()), 4),
            "train_time_seconds": round(train_seconds, 2),
        },
        "test_metrics": {
            "loss": round(float(eval_res.get("loss", 0.0)), 4),
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "specificity": round(spec, 4),
            "roc_auc": round(auc_val, 4) if not np.isnan(auc_val) else None,
            "threshold": threshold,
        },
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "per_raw_class_test": per_raw_class,
        "inference_speed": speed,
        "classification_report": report_dict,
    }

    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics


def train_single_run(
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    class_weight: dict[int, float] | None,
    img_size: int,
    pool_size: int,
    hidden_units: tuple[int, ...],
    dropout: float,
    l2_reg: float,
    lr: float,
    epochs: int,
    patience: int,
    ckpt_path: Path,
    run_name: str,
) -> tuple[keras.Model, pd.DataFrame, float]:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model = build_ann_model(
        img_size=img_size,
        pool_size=pool_size,
        hidden_units=hidden_units,
        dropout=dropout,
        l2_reg=l2_reg,
        learning_rate=lr,
        name=run_name,
    )
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=max(2, patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    t0 = time.perf_counter()
    hist = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )
    train_seconds = time.perf_counter() - t0
    history_df = pd.DataFrame(hist.history)
    best_model = keras.models.load_model(str(ckpt_path))
    return best_model, history_df, train_seconds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình ANN phân loại khối u não (Keras).")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--model-out", type=Path, default=PROJECT_ROOT / "models" / "ann_binary.keras")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results" / "ann")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument(
        "--pool-size",
        type=int,
        default=4,
        help="Giảm chiều không gian trước Flatten (4 -> 56x56x3 = 9.408 chiều; đặt 1 để Flatten trực tiếp).",
    )
    parser.add_argument(
        "--hidden-units",
        type=int,
        nargs="+",
        default=[256, 128],
        help="Số nơ-ron các tầng ẩn Dense (vd: --hidden-units 256 128).",
    )
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-class-weight", action="store_true", help="Tắt cân bằng trọng số lớp.")
    parser.add_argument(
        "--grid-search",
        action="store_true",
        help="Thử nghiệm nhiều cấu hình Dense tương tự baseline (1-2 tầng ẩn x 64/128/256 nơ-ron) và giữ mô hình tốt nhất.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    gpus = configure_gpu_memory_growth()

    train_dir = args.data_dir / "train"
    val_dir = args.data_dir / "val"
    test_dir = args.data_dir / "test"

    train_counts = count_split_classes(train_dir)
    val_counts = count_split_classes(val_dir)
    test_counts = count_split_classes(test_dir)
    class_weight = None if args.no_class_weight else compute_balanced_class_weight(train_counts)

    print(f"TensorFlow : {tf.__version__} | GPU: {gpus if gpus else 'CPU'}")
    print(f"Train      : {train_counts} | class_weight={class_weight}")
    print(f"Val        : {val_counts}")
    print(f"Test       : {test_counts}")

    train_ds, _ = make_dataset(train_dir, args.img_size, args.batch_size, shuffle=True, seed=args.seed)
    val_ds, _ = make_dataset(val_dir, args.img_size, args.batch_size, shuffle=False, seed=args.seed)
    test_ds, test_paths = make_dataset(test_dir, args.img_size, args.batch_size, shuffle=False, seed=args.seed)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)

    if args.grid_search:
        candidates = [
            (64,),
            (128,),
            (256,),
            (64, 64),
            (128, 64),
            (256, 128),
        ]
        grid_rows = []
        best_val_loss = float("inf")
        best_pack = None

        for units in candidates:
            tag = "x".join(str(u) for u in units)
            run_name = f"ann_{tag}"
            tmp_ckpt = args.results_dir / f"tmp_{run_name}.keras"
            print(f"\n=== Grid Search: {run_name} ===")
            model, hist_df, train_sec = train_single_run(
                train_ds=train_ds,
                val_ds=val_ds,
                class_weight=class_weight,
                img_size=args.img_size,
                pool_size=args.pool_size,
                hidden_units=units,
                dropout=args.dropout,
                l2_reg=args.l2,
                lr=args.lr,
                epochs=args.epochs,
                patience=args.patience,
                ckpt_path=tmp_ckpt,
                run_name=run_name,
            )
            min_vl = float(hist_df["val_loss"].min())
            max_va = float(hist_df["val_accuracy"].max())
            grid_rows.append(
                {
                    "model": run_name,
                    "hidden_units": str(list(units)),
                    "params": int(model.count_params()),
                    "best_val_loss": round(min_vl, 4),
                    "best_val_acc": round(max_va, 4),
                    "epochs_ran": int(len(hist_df)),
                    "train_time_s": round(train_sec, 1),
                }
            )
            if min_vl < best_val_loss:
                best_val_loss = min_vl
                best_pack = (model, hist_df, train_sec, units)
                model.save(str(args.model_out))
            if tmp_ckpt.exists():
                tmp_ckpt.unlink()

        pd.DataFrame(grid_rows).sort_values("best_val_loss").to_csv(
            args.results_dir / "grid_search_results.csv", index=False, encoding="utf-8-sig"
        )
        assert best_pack is not None
        best_model, history_df, train_seconds, chosen_units = best_pack
    else:
        chosen_units = tuple(args.hidden_units)
        best_model, history_df, train_seconds = train_single_run(
            train_ds=train_ds,
            val_ds=val_ds,
            class_weight=class_weight,
            img_size=args.img_size,
            pool_size=args.pool_size,
            hidden_units=chosen_units,
            dropout=args.dropout,
            l2_reg=args.l2,
            lr=args.lr,
            epochs=args.epochs,
            patience=args.patience,
            ckpt_path=args.model_out,
            run_name="ann_binary",
        )

    config = {
        "img_size": args.img_size,
        "pool_size": args.pool_size,
        "hidden_units": list(chosen_units),
        "dropout": args.dropout,
        "l2": args.l2,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "optimizer": "Adam",
        "learning_rate": args.lr,
        "patience": args.patience,
        "class_weight": class_weight,
        "seed": args.seed,
        "grid_search": args.grid_search,
    }

    metrics = evaluate_and_export(
        model=best_model,
        test_ds=test_ds,
        test_file_paths=test_paths,
        history_df=history_df,
        results_dir=args.results_dir,
        img_size=args.img_size,
        threshold=args.threshold,
        train_seconds=train_seconds,
        config=config,
    )

    print("\nKẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST")
    print(json.dumps(metrics["test_metrics"], ensure_ascii=False, indent=2))
    print("Confusion Matrix:", metrics["confusion_matrix"])
    print("Tốc độ suy luận :", metrics["inference_speed"])
    print(f"Đã lưu mô hình  : {args.model_out}")
    print(f"Đã lưu kết quả  : {args.results_dir}")


if __name__ == "__main__":
    main()
