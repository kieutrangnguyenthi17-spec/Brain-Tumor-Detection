"""Baseline truyền thống: HOG + Linear SVM (phân loại nhị phân khối u não MRI).

Mặc định lưu:
- Trọng số : models/hogsvm/hog_svm_binary.joblib
- Kết quả  : results/HOGSVM/ (metrics.json, val_tuning.csv, test_predictions.csv,
             confusion_matrix.png, roc_curve.png)
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent if CURRENT_FILE.parent.name == "src" else CURRENT_FILE.parent

CLASS_NAMES = ["no_tumor", "tumor"]  # 0 = no_tumor, 1 = tumor
RAW_PREFIXES = ("glioma", "meningioma", "pituitary", "notumor")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_split(split_dir: Path) -> tuple[list[Path], np.ndarray, dict[str, int]]:
    paths, labels, counts = [], [], {}
    for idx, cls in enumerate(CLASS_NAMES):
        cls_dir = split_dir / cls
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Thiếu thư mục: {cls_dir}")
        files = sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        counts[cls] = len(files)
        paths.extend(files)
        labels.extend([idx] * len(files))
    return paths, np.asarray(labels, dtype=np.int32), counts


def make_hog(size: int = 128, cell: int = 16, nbins: int = 9) -> cv2.HOGDescriptor:
    block = cell * 2
    return cv2.HOGDescriptor((size, size), (block, block), (cell, cell), (cell, cell), nbins)


def read_gray(path: Path, size: int) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    return img if img.shape == (size, size) else cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def extract_hog(paths: list[Path], size: int, cell: int, nbins: int, workers: int = 4) -> np.ndarray:
    def _one(p: Path) -> np.ndarray:
        return make_hog(size, cell, nbins).compute(read_gray(p, size)).reshape(-1).astype(np.float32)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        return np.vstack(list(ex.map(_one, paths))).astype(np.float32)


def make_svc(c_val: float, max_iter: int, seed: int) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", LinearSVC(C=c_val, class_weight="balanced", dual="auto", max_iter=max_iter, random_state=seed)),
    ])


def infer_raw_class(path: Path) -> str:
    stem = path.stem.lower()
    return next((p for p in RAW_PREFIXES if stem.startswith(p)), "unknown")


def benchmark_speed(clf, paths: list[Path], size: int, cell: int, nbins: int) -> dict[str, float]:
    hog = make_hog(size, cell, nbins)
    img0 = read_gray(paths[0], size)
    _ = clf.predict_proba(hog.compute(img0).reshape(1, -1))  # warm-up

    t0 = time.perf_counter()
    for _ in range(30):
        _ = clf.predict_proba(hog.compute(img0).reshape(1, -1))
    s_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

    subset = paths[: min(256, len(paths))]
    tb0 = time.perf_counter()
    feats = np.vstack([hog.compute(read_gray(p, size)).reshape(-1) for p in subset])
    _ = clf.predict_proba(feats)
    b_sec = time.perf_counter() - tb0
    return {
        "single_image_ms": round(s_ms, 2),
        "single_image_fps": round(1000.0 / s_ms, 1) if s_ms > 0 else 0.0,
        "batch_ms_per_image": round(b_sec * 1000.0 / len(subset), 2) if subset else 0.0,
        "batch_fps": round(len(subset) / b_sec, 1) if b_sec > 0 else 0.0,
    }


def save_plots(cm: np.ndarray, y_true: np.ndarray, y_prob: np.ndarray, auc_val: float, out_dir: Path) -> None:
    # 1. Confusion Matrix
    fig, ax = plt.subplots(figsize=(5.0, 4.4), facecolor="white")
    im = ax.imshow(cm, cmap="Purples")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    labels = ["No Tumor (0)", "Tumor (1)"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels,
           xlabel="Nhãn dự đoán", ylabel="Nhãn thực tế", title="Confusion Matrix — HOG + SVM")
    total, thr = cm.sum(), cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            c = int(cm[i, j])
            ax.text(j, i, f"{c}\n({c / total * 100:.1f}%)", ha="center", va="center",
                    color="white" if c > thr else "#1F1D2B", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. ROC Curve
    if not np.isnan(auc_val):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        fig, ax = plt.subplots(figsize=(5.2, 4.4), facecolor="white")
        ax.plot(fpr, tpr, color="#5B4B8A", lw=2.2, label=f"HOG + SVM (AUC = {auc_val:.4f})")
        ax.plot([0, 1], [0, 1], color="#888", lw=1.2, ls="--", label="Random (0.50)")
        ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve — HOG + SVM",
               xlim=(-0.01, 1.01), ylim=(-0.01, 1.01))
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out_dir / "roc_curve.png", dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Baseline HOG + Linear SVM (Brain Tumor Binary).")
    p.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    p.add_argument("--model-out", type=Path, default=PROJECT_ROOT / "models" / "hogsvm" / "hog_svm_binary.joblib")
    p.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results" / "HOGSVM" / "crop_aug")
    p.add_argument("--hog-size", type=int, default=128)
    p.add_argument("--cell-size", type=int, default=16)
    p.add_argument("--nbins", type=int, default=9)
    p.add_argument("--c-grid", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0])
    p.add_argument("--max-iter", type=int, default=5000)
    p.add_argument("--cv-calib", type=int, default=3)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    tr_paths, y_tr, tr_cnt = list_split(args.data_dir / "train")
    va_paths, y_va, va_cnt = list_split(args.data_dir / "val")
    te_paths, y_te, te_cnt = list_split(args.data_dir / "test")
    print(f"Train: {tr_cnt} | Val: {va_cnt} | Test: {te_cnt}")

    t0 = time.perf_counter()
    X_tr = extract_hog(tr_paths, args.hog_size, args.cell_size, args.nbins, args.workers)
    X_va = extract_hog(va_paths, args.hog_size, args.cell_size, args.nbins, args.workers)
    X_te = extract_hog(te_paths, args.hog_size, args.cell_size, args.nbins, args.workers)
    feat_s = time.perf_counter() - t0
    print(f"HOG dim={X_tr.shape[1]:,} (trích xuất {feat_s:.1f}s)")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)

    # Chọn C tốt nhất trên tập Validation
    t_tr0 = time.perf_counter()
    tuning, best_c, best_vf1 = [], args.c_grid[0], -1.0
    for c_val in args.c_grid:
        pipe = make_svc(c_val, args.max_iter, args.seed).fit(X_tr, y_tr)
        vp = pipe.predict(X_va)
        vf1 = float(f1_score(y_va, vp, zero_division=0))
        vacc = float(accuracy_score(y_va, vp))
        tuning.append({"C": c_val, "val_accuracy": round(vacc, 4), "val_f1": round(vf1, 4)})
        print(f"  C={c_val:<6g} | val_acc={vacc:.4f} | val_f1={vf1:.4f}")
        if vf1 > best_vf1:
            best_vf1, best_c = vf1, c_val

    pd.DataFrame(tuning).to_csv(args.results_dir / "val_tuning.csv", index=False, encoding="utf-8-sig")

    # Huấn luyện mô hình cuối có hiệu chuẩn xác suất
    clf = CalibratedClassifierCV(make_svc(best_c, args.max_iter, args.seed), method="sigmoid", cv=args.cv_calib)
    clf.fit(X_tr, y_tr)
    train_s = time.perf_counter() - t_tr0

    joblib.dump(
        {"model": clf, "hog_config": {"hog_size": args.hog_size, "cell_size": args.cell_size, "nbins": args.nbins},
         "class_names": CLASS_NAMES, "threshold": args.threshold},
        args.model_out,
        compress=3,
    )

    # Đánh giá trên tập Test
    y_prob = clf.predict_proba(X_te)[:, 1].astype(np.float32)
    y_pred = (y_prob >= args.threshold).astype(int)
    cm = confusion_matrix(y_te, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    auc_val = float(roc_auc_score(y_te, y_prob)) if len(np.unique(y_te)) > 1 else float("nan")
    speed = benchmark_speed(clf, te_paths, args.hog_size, args.cell_size, args.nbins)

    df_preds = pd.DataFrame({
        "filename": [p.name for p in te_paths],
        "raw_class": [infer_raw_class(p) for p in te_paths],
        "y_true": y_te, "y_prob": np.round(y_prob, 6), "y_pred": y_pred, "correct": y_te == y_pred,
    })
    df_preds.to_csv(args.results_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    per_raw = {
        rc: {"total": int(len(g)), "correct": int(g["correct"].sum()),
             "errors": int((~g["correct"]).sum()), "accuracy": round(float(g["correct"].mean()), 4)}
        for rc, g in df_preds.groupby("raw_class")
    }
    save_plots(cm, y_te, y_prob, auc_val, args.results_dir)

    metrics = {
        "model_name": "hog_linear_svm",
        "feature_dim": int(X_tr.shape[1]),
        "config": {"hog_size": args.hog_size, "cell_size": args.cell_size, "nbins": args.nbins,
                   "best_c": best_c, "cv_calib": args.cv_calib, "seed": args.seed},
        "training": {"feature_extract_seconds": round(feat_s, 2), "train_time_seconds": round(train_s, 2),
                     "best_val_f1": round(best_vf1, 4)},
        "test_metrics": {
            "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
            "precision": round(float(precision_score(y_te, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_te, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_te, y_pred, zero_division=0)), 4),
            "specificity": round(tn / (tn + fp), 4) if (tn + fp) else 0.0,
            "roc_auc": round(auc_val, 4) if not np.isnan(auc_val) else None,
            "threshold": args.threshold,
        },
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "per_raw_class_test": per_raw,
        "inference_speed": speed,
        "classification_report": classification_report(y_te, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0),
    }
    (args.results_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nKẾT QUẢ HOG + SVM")
    print(json.dumps(metrics["test_metrics"], indent=2))
    print("Confusion Matrix:", metrics["confusion_matrix"])
    print("Tốc độ suy luận :", speed)
    print(f"Model  : {args.model_out}")
    print(f"Results: {args.results_dir}")


if __name__ == "__main__":
    main()
