"""Ứng dụng Web Streamlit — Phát hiện khối u não trên ảnh MRI (Binary Classification).
Tính năng chính:
- 3 nguồn đầu vào: tải ảnh từ máy, chụp trực tiếp bằng camera, hoặc chọn ảnh mẫu từ tập Test.
- Chạy toàn bộ pipeline tiền xử lý import trực tiếp từ `preprocess.py` và hiển thị đầy đủ các ảnh trung gian.
- Tự động nạp mô hình Keras (.keras, .h5) hoặc PyTorch (.pt, .pth), .joblib từ `models/` (có chế độ Demo khi chưa có weights).
- Hiển thị kết quả dự đoán (nhãn, xác suất, thời gian ms & tốc độ FPS), Grad-CAM overlay (Keras & PyTorch),
  và nhánh mở rộng tách vùng nghi ngờ u (Segmentation Mask + Bounding Box kết hợp hậu xử lý hình thái học).
- Kiểm thử hàng loạt (xuất CSV) và kiểm thử độ bền vững đủ 5 điều kiện (ánh sáng, nhiễu, mờ, góc chụp, độ phân giải).
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import preprocess as pp

MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
STATS_PATH = DATA_DIR / "dataset_stats.json"
FIGURES_DIR = DATA_DIR / "figures"

CLASS_LABELS = {
    0: "Không có khối u (No Tumor)",
    1: "Có khối u não (Tumor)",
}

st.set_page_config(
    page_title="Brain Tumor MRI Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --accent: #5B4B8A;
        --accent-dark: #45376B;
        --accent-soft: #F3F1F8;
        --border: #E2E0EA;
        --text-main: #1F1D2B;
        --text-muted: #5C596D;
        --danger-bg: #FDF2F2;
        --danger-border: #D9534F;
        --danger-text: #9B2C2C;
        --safe-bg: #F1F7F4;
        --safe-border: #3B8260;
        --safe-text: #22543D;
    }

    .stApp {
        background-color: #FFFFFF;
        color: var(--text-main);
    }

    section[data-testid="stSidebar"] {
        background-color: #FAF9FC;
        border-right: 1px solid var(--border);
    }

    h1, h2, h3, h4 {
        color: var(--text-main);
        letter-spacing: -0.01em;
    }

    .app-header {
        border-bottom: 2px solid var(--accent);
        padding-bottom: 0.75rem;
        margin-bottom: 1.25rem;
    }

    .app-subtitle {
        color: var(--text-muted);
        font-size: 0.95rem;
        margin-top: 0.25rem;
    }

    .result-card {
        border-radius: 8px;
        padding: 1rem 1.25rem;
        border: 1px solid var(--border);
        border-left-width: 5px;
        margin-bottom: 1rem;
    }

    .result-tumor {
        background-color: var(--danger-bg);
        border-color: var(--danger-border);
        color: var(--danger-text);
    }

    .result-normal {
        background-color: var(--safe-bg);
        border-color: var(--safe-border);
        color: var(--safe-text);
    }

    .result-title {
        font-size: 1.25rem;
        font-weight: 700;
        margin: 0;
    }

    .result-meta {
        font-size: 0.9rem;
        margin-top: 0.35rem;
        color: var(--text-main);
    }

    .pipeline-flow {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
        padding: 0.85rem 1rem;
        background-color: #FAF9FC;
        border: 1px solid var(--border);
        border-radius: 8px;
        margin-bottom: 1rem;
        font-size: 0.9rem;
    }

    .pipeline-node {
        background-color: #FFFFFF;
        border: 1px solid var(--accent);
        color: var(--text-main);
        border-radius: 6px;
        padding: 0.35rem 0.7rem;
        font-weight: 600;
    }

    .pipeline-arrow {
        color: var(--accent);
        font-weight: 700;
    }

    .stButton > button[kind="primary"] {
        background-color: var(--accent);
        border: 1px solid var(--accent);
        color: #FFFFFF;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: var(--accent-dark);
        border-color: var(--accent-dark);
    }

    .disclaimer-box {
        background-color: var(--accent-soft);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 0.65rem 0.9rem;
        font-size: 0.84rem;
        color: var(--text-muted);
        margin-top: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# HELPERS_START

def decode_uploaded_bgr(file_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    decoded = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    return pp.ensure_bgr_uint8(decoded)


def discover_model_files() -> list[Path]:
    if not MODELS_DIR.exists():
        return []
    exts = {".keras", ".h5", ".pt", ".pth", ".joblib"}
    return sorted(
        [p for p in MODELS_DIR.rglob("*") if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: p.name.lower(),
    )


def discover_sample_images(limit_per_class: int = 4) -> dict[str, Path]:
    """Lấy nhanh vài ảnh mẫu từ data/raw/Testing (hoặc data/processed/test) để demo."""
    samples: dict[str, Path] = {}
    try:
        dataset_root = pp.find_dataset_root(DATA_DIR / "raw")
        testing_dir = dataset_root / "Testing"
        for raw_class in pp.RAW_CLASSES:
            try:
                cdir = pp.resolve_class_dir(testing_dir, raw_class)
            except FileNotFoundError:
                continue
            for idx, p in enumerate(pp.list_images(cdir)[:limit_per_class], start=1):
                label = f"{raw_class} ({pp.RAW_TO_BINARY[raw_class]}) #{idx} — {p.name}"
                samples[label] = p
        if samples:
            return samples
    except FileNotFoundError:
        pass

    proc_test = DATA_DIR / "processed" / "test"
    if proc_test.exists():
        for bcls in pp.BINARY_CLASSES:
            cdir = proc_test / bcls
            if cdir.is_dir():
                for idx, p in enumerate(pp.list_images(cdir)[:limit_per_class], start=1):
                    samples[f"{bcls} #{idx} — {p.name}"] = p
    return samples


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def load_model_cached(model_path_str: str):
    path = Path(model_path_str)
    suffix = path.suffix.lower()
    if suffix == ".joblib":
        import joblib

        return ("sklearn", joblib.load(path))
    if suffix in {".keras", ".h5"}:
        import tensorflow as tf

        model = tf.keras.models.load_model(str(path), compile=False)
        return ("keras", model)
    if suffix in {".pt", ".pth"}:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            model = torch.load(str(path), map_location=device, weights_only=False)
        except TypeError:
            model = torch.load(str(path), map_location=device)
        if isinstance(model, dict):
            raise ValueError(
                "File .pt/.pth này chỉ chứa state_dict (trọng số), chưa kèm kiến trúc mạng. "
                "Hãy xuất bằng torch.save(model, ...) hoặc torch.jit.script(model)."
            )
        if hasattr(model, "eval"):
            model.eval()
        return ("torch", (model, device))
    raise ValueError(f"Định dạng mô hình chưa hỗ trợ: {suffix}")


def _extract_tumor_prob_from_output(output: np.ndarray) -> float:
    """Chuẩn hóa đầu ra mô hình nhị phân (1 nút sigmoid/logit hoặc 2 nút softmax/logit) về xác suất lớp tumor."""
    arr = np.asarray(output, dtype=np.float32).squeeze()
    if arr.ndim == 0:
        val = float(arr)
        if val < 0.0 or val > 1.0:
            val = float(1.0 / (1.0 + np.exp(-val)))
        return float(np.clip(val, 0.0, 1.0))
    if arr.size == 1:
        val = float(arr.reshape(-1)[0])
        if val < 0.0 or val > 1.0:
            val = float(1.0 / (1.0 + np.exp(-val)))
        return float(np.clip(val, 0.0, 1.0))
    if arr.size >= 2:
        vec = arr.reshape(-1)[:2]
        if np.any(vec < 0.0) or not np.isclose(vec.sum(), 1.0, atol=1e-2):
            exp_v = np.exp(vec - np.max(vec))
            vec = exp_v / exp_v.sum()
        return float(np.clip(vec[1], 0.0, 1.0))
    return 0.5


def compute_keras_gradcam(model, img_batch: np.ndarray) -> np.ndarray | None:
    """Sinh bản đồ nhiệt Grad-CAM tự động cho mô hình Keras (tìm lớp Conv2D cuối cùng)."""
    try:
        import tensorflow as tf

        last_conv = None
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv = layer
                break
            if hasattr(layer, "layers"):
                for sub in reversed(layer.layers):
                    if isinstance(sub, tf.keras.layers.Conv2D):
                        last_conv = sub
                        break
                if last_conv is not None:
                    break
        if last_conv is None:
            return None

        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[last_conv.output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(img_batch, training=False)
            if isinstance(preds, (list, tuple)):
                preds = preds[0]
            class_channel = preds[:, 0] if preds.shape[-1] == 1 else preds[:, 1]

        grads = tape.gradient(class_channel, conv_outputs)
        if grads is None:
            return None
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception:
        return None


def compute_torch_gradcam(model, tensor) -> np.ndarray | None:
    """Sinh bản đồ nhiệt Grad-CAM tự động cho mô hình PyTorch (tìm lớp nn.Conv2d cuối cùng)."""
    try:
        import torch
        import torch.nn as nn

        last_conv = None
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        if last_conv is None:
            return None

        activations = []
        gradients = []

        def fwd_hook(_module, _inp, output):
            activations.append(output)

        def bwd_hook(_module, _grad_in, grad_out):
            gradients.append(grad_out[0])

        h_fwd = last_conv.register_forward_hook(fwd_hook)
        h_bwd = last_conv.register_full_backward_hook(bwd_hook)
        try:
            model.zero_grad()
            inp = tensor.clone().detach().requires_grad_(True)
            out = model(inp)
            if isinstance(out, (list, tuple)):
                out = out[0]
            target = out[:, 0].sum() if out.shape[-1] == 1 else out[:, 1].sum()
            target.backward()
        finally:
            h_fwd.remove()
            h_bwd.remove()

        if not activations or not gradients:
            return None
        acts = activations[0].detach()[0]
        grads = gradients[0].detach()[0]
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=0))
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy().astype(np.float32)
    except Exception:
        return None


def overlay_heatmap(rgb_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    h, w = rgb_image.shape[:2]
    hm_resized = cv2.resize(heatmap.astype(np.float32), (w, h))
    hm_uint8 = np.uint8(np.clip(hm_resized * 255.0, 0, 255))
    colored_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb_image, 1.0 - alpha, colored_rgb, alpha, 0)


def segment_tumor_region(
    processed_bgr: np.ndarray,
    heatmap: np.ndarray | None,
    cam_threshold: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Mở rộng: Tách vùng nghi ngờ khối u (Segmentation Mask + Bounding Box).

    Kết hợp vùng não nội sọ (ngưỡng ảnh xám + Morphology) với bản đồ nhiệt Grad-CAM
    (hoặc ngưỡng Otsu nội sọ khi không có Grad-CAM) để khoanh vùng nghi ngờ khối u.
    """
    h, w = processed_bgr.shape[:2]
    rgb = pp.to_rgb(processed_bgr)
    gray = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, brain_mask = cv2.threshold(blur, 30, 255, cv2.THRESH_BINARY)
    kernel_brain = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    brain_mask = cv2.morphologyEx(brain_mask, cv2.MORPH_CLOSE, kernel_brain)
    brain_mask = cv2.erode(brain_mask, kernel_brain, iterations=1)
    brain_area = int(np.count_nonzero(brain_mask))

    if heatmap is not None:
        hm = cv2.resize(heatmap.astype(np.float32), (w, h))
        hm = np.clip(hm, 0.0, 1.0)
        raw_mask = np.where(hm >= cam_threshold, 255, 0).astype(np.uint8)
        raw_mask = cv2.bitwise_and(raw_mask, brain_mask)
        method = f"Grad-CAM (ngưỡng {cam_threshold:.2f}) + Morphology"
    else:
        brain_pixels = blur[brain_mask > 0]
        if brain_pixels.size > 0:
            otsu_val, _ = cv2.threshold(brain_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            raw_mask = np.where((blur >= otsu_val) & (brain_mask > 0), 255, 0).astype(np.uint8)
        else:
            raw_mask = np.zeros((h, w), dtype=np.uint8)
        method = "Otsu nội sọ + Morphology"

    kernel_seg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel_seg)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel_seg)

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_mask = np.zeros((h, w), dtype=np.uint8)
    annotated = rgb.copy()
    bbox = None

    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) >= 25:
            cv2.drawContours(final_mask, [largest], -1, 255, thickness=-1)
            x, y, bw, bh = cv2.boundingRect(largest)
            bbox = (int(x), int(y), int(bw), int(bh))

            overlay = annotated.copy()
            overlay[final_mask > 0] = (155, 44, 44)
            annotated = cv2.addWeighted(annotated, 0.65, overlay, 0.35, 0)
            cv2.drawContours(annotated, [largest], -1, (255, 215, 0), 2)
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (220, 38, 38), 2)

    seg_pixels = int(np.count_nonzero(final_mask))
    area_pct = (seg_pixels / float(brain_area) * 100.0) if brain_area > 0 else 0.0
    info = {
        "method": method,
        "seg_pixels": seg_pixels,
        "brain_pixels": brain_area,
        "area_ratio_pct": round(area_pct, 2),
        "bbox": bbox,
    }
    return final_mask, annotated, info


def demo_heuristic_predict(processed_bgr: np.ndarray) -> tuple[float, np.ndarray]:
    """Dự đoán giả lập phục vụ kiểm thử giao diện khi chưa có file trọng số mô hình."""
    gray = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    blur = cv2.GaussianBlur(gray, (15, 15), 0)
    high_intensity = np.clip((blur - float(np.percentile(blur, 75))) / 0.35, 0.0, 1.0)
    score = float(np.clip(0.25 + 1.4 * float(high_intensity.mean()), 0.05, 0.95))
    heatmap = high_intensity / (float(high_intensity.max()) + 1e-8)
    return score, heatmap


def run_inference(
    processed_bgr: np.ndarray,
    model_bundle,
    need_gradcam: bool = True,
) -> tuple[float, np.ndarray | None, float]:
    """Chạy suy luận và trả về (prob_tumor, heatmap_0_1, elapsed_ms)."""
    rgb = pp.to_rgb(processed_bgr)
    x_norm = pp.normalize_image(rgb)  # float32 trong [0, 1]

    t0 = time.perf_counter()
    if model_bundle is None:
        prob_tumor, heatmap = demo_heuristic_predict(processed_bgr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return prob_tumor, (heatmap if need_gradcam else None), elapsed_ms

    framework, model_obj = model_bundle
    if framework == "sklearn":
        from src.train_hogsvm import make_hog

        cfg = model_obj["hog_config"]
        size = cfg["hog_size"]
        gray = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
        feat = make_hog(size, cfg["cell_size"], cfg["nbins"]).compute(gray).reshape(1, -1)
        prob_tumor = float(model_obj["model"].predict_proba(feat)[0, 1])
        heatmap = None
    elif framework == "keras":
        batch = np.expand_dims(x_norm, axis=0)
        preds = model_obj.predict(batch, verbose=0)
        prob_tumor = _extract_tumor_prob_from_output(preds)
        heatmap = compute_keras_gradcam(model_obj, batch) if need_gradcam else None
    elif framework == "torch":
        import torch

        model, device = model_obj
        tensor = torch.from_numpy(x_norm.transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(tensor)
            if isinstance(out, (list, tuple)):
                out = out[0]
            prob_tumor = _extract_tumor_prob_from_output(out.detach().cpu().numpy())
        heatmap = compute_torch_gradcam(model, tensor) if need_gradcam else None
    else:
        raise ValueError(f"Framework không hợp lệ: {framework}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return prob_tumor, heatmap, elapsed_ms


def build_robustness_variants(base_proc: np.ndarray, seed: int = pp.SEED) -> list[tuple[str, str, np.ndarray]]:
    """Tạo đầy đủ 5 nhóm biến thể kiểm thử độ bền vững theo Mục 2.5 Phiếu điểm:
    Góc chụp, Ánh sáng, Nhiễu, Mờ và Độ phân giải.
    """
    rng = np.random.default_rng(seed)
    h, w = base_proc.shape[:2]

    def _rotate(img: np.ndarray, deg: float) -> np.ndarray:
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
        return cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    def _bright(img: np.ndarray, factor: float) -> np.ndarray:
        return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    def _noise(img: np.ndarray, sigma: float) -> np.ndarray:
        n = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)

    def _blur(img: np.ndarray, ksize: int) -> np.ndarray:
        return cv2.GaussianBlur(img, (ksize, ksize), 0)

    def _low_res(img: np.ndarray, scale: float) -> np.ndarray:
        small = cv2.resize(img, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    return [
        ("Chuẩn", "Ảnh gốc đã xử lý", base_proc),
        ("Góc chụp", "Xoay +10°", _rotate(base_proc, 10.0)),
        ("Góc chụp", "Xoay -10°", _rotate(base_proc, -10.0)),
        ("Góc chụp", "Lật ngang", cv2.flip(base_proc, 1)),
        ("Ánh sáng", "Tối hơn (-15%)", _bright(base_proc, 0.85)),
        ("Ánh sáng", "Sáng hơn (+15%)", _bright(base_proc, 1.15)),
        ("Nhiễu", "Nhiễu Gaussian (σ=8)", _noise(base_proc, 8.0)),
        ("Mờ", "Làm mờ Gaussian (5×5)", _blur(base_proc, 5)),
        ("Độ phân giải", "Giảm 50% phân giải", _low_res(base_proc, 0.5)),
    ]


def load_stats() -> dict | None:
    if not STATS_PATH.exists():
        return None
    try:
        return json.loads(STATS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None
# HELPERS_END

# Sidebar cấu hình

with st.sidebar:
    st.markdown("### Cấu hình hệ thống")

    model_files = discover_model_files()
    model_options = ["Chế độ Demo (chưa nạp weights)"] + [
        str(p.relative_to(PROJECT_ROOT)) for p in model_files
    ]
    selected_model_label = st.selectbox(
        "Mô hình dự đoán",
        options=model_options,
        help="Đặt file .keras, .h5, .pt hoặc .pth vào thư mục models/ để tự động nhận diện.",
    )

    model_bundle = None
    is_demo_mode = selected_model_label == model_options[0]
    if not is_demo_mode:
        try:
            model_bundle = load_model_cached(str(PROJECT_ROOT / selected_model_label))
            st.success(f"Đã nạp: {Path(selected_model_label).name}")
        except Exception as exc:
            st.error(f"Lỗi nạp mô hình: {exc}")
            is_demo_mode = True
    else:
        st.info("Chế độ Demo giao diện. Chép file weights của TV2 vào `models/` để chạy mô hình thật.")

    st.divider()
    st.markdown("### Pipeline Tiền xử lý & Mở rộng")
    enable_crop = st.checkbox(
        "Cắt viền đen theo contour (Crop)",
        value=True,
        help="Khớp cấu hình mặc định trong preprocess.py.",
    )
    enable_clahe = st.checkbox(
        "Tăng cường tương phản (CLAHE)",
        value=False,
        help="Chỉ bật nếu mô hình được huấn luyện với nhánh --clahe.",
    )
    show_intermediate = st.checkbox(
        "Hiển thị các ảnh trung gian (Mục 1.5)",
        value=True,
        help="Trình bày trực tiếp từng bước tiền xử lý ảnh khi demo.",
    )
    enable_segmentation = st.checkbox(
        "Mở rộng: Tách vùng u (Segmentation)",
        value=True,
        help="Trích xuất Segmentation Mask & Bounding Box từ vùng Grad-CAM + Morphology.",
    )
    threshold = st.slider(
        "Ngưỡng phân loại (Tumor)",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
    )
    cam_seg_threshold = st.slider(
        "Ngưỡng tách vùng Grad-CAM",
        min_value=0.25,
        max_value=0.80,
        value=0.50,
        step=0.05,
        disabled=not enable_segmentation,
    )

    st.divider()
    stats_data = load_stats()
    st.markdown("### Thông số cố định")
    st.caption(f"Đầu vào mô hình: `{pp.IMAGE_SIZE}×{pp.IMAGE_SIZE}×3`")
    st.caption("Chuẩn hóa: `RGB float32 [0, 1]`")
    st.caption("Nhãn: `0 = no_tumor` | `1 = tumor`")
    if stats_data:
        grand_total = stats_data["split"]["grand_total_images_after_augment"]
        st.caption(f"Tổng ảnh đã xử lý: `{grand_total:,}`")

# Tiêu đề chính

st.markdown(
    """
    <div class="app-header">
        <h1 style="margin:0;">Phát hiện Khối u Não trên Ảnh MRI</h1>
        <div class="app-subtitle">
            Nhiệm vụ: Binary Classification (No Tumor / Tumor) · Grad-CAM Overlay &amp; Mở rộng Segmentation · Pipeline đồng bộ <code>preprocess.py</code>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_eda = st.tabs(
    [
        "1. Demo Chẩn đoán & Ảnh trung gian",
        "2. Đánh giá hàng loạt & Độ bền vững",
        "3. Pipeline tổng thể & Thống kê Dataset",
    ]
)

# TAB 1: Chẩn đoán đơn lẻ (File / Camera / Mẫu Test + Trung gian + Grad-CAM + Segmentation)
with tab_single:
    input_source = st.radio(
        "Chọn nguồn ảnh đầu vào",
        options=["Tải ảnh từ máy", "Chụp bằng Camera", "Chọn ảnh mẫu từ tập Test"],
        horizontal=True,
    )

    input_bgr = None
    input_name = None

    if input_source == "Tải ảnh từ máy":
        uploaded_file = st.file_uploader(
            "Chọn ảnh MRI từ máy tính",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
            key="single_uploader",
        )
        if uploaded_file is not None:
            input_bgr = decode_uploaded_bgr(uploaded_file.getvalue())
            input_name = uploaded_file.name
            if input_bgr is None:
                st.error("Không đọc được file ảnh tải lên. Hãy kiểm tra định dạng file.")

    elif input_source == "Chụp bằng Camera":
        cam_file = st.camera_input("Chụp ảnh phim MRI từ camera")
        if cam_file is not None:
            input_bgr = decode_uploaded_bgr(cam_file.getvalue())
            input_name = "camera_capture.jpg"
            if input_bgr is None:
                st.error("Không đọc được ảnh chụp từ camera.")

    else:
        sample_map = discover_sample_images(limit_per_class=4)
        if not sample_map:
            st.warning("Không tìm thấy ảnh mẫu trong `data/raw/Testing` hoặc `data/processed/test`.")
        else:
            sample_choice = st.selectbox(
                "Chọn ảnh mẫu",
                options=["— Chọn một ảnh —"] + list(sample_map.keys()),
            )
            if sample_choice != "— Chọn một ảnh —":
                sample_path = sample_map[sample_choice]
                input_bgr = pp.read_bgr(sample_path)
                input_name = sample_path.name

    if input_bgr is None:
        st.info("Hãy chọn một ảnh MRI từ máy, chụp bằng camera, hoặc chọn ảnh mẫu để chạy toàn bộ pipeline.")
    else:
        t_pre0 = time.perf_counter()
        try:
            processed_bgr, cropped_ok, debug = pp.preprocess_bgr(
                input_bgr,
                size=pp.IMAGE_SIZE,
                enable_crop=enable_crop,
                enable_clahe=enable_clahe,
                with_debug=True,
            )
        except ValueError as err:
            st.error(f"Lỗi tiền xử lý: {err}")
            st.stop()
        pre_ms = (time.perf_counter() - t_pre0) * 1000.0

        prob_tumor, heatmap, infer_ms = run_inference(
            processed_bgr, model_bundle=model_bundle, need_gradcam=True
        )
        total_ms = pre_ms + infer_ms
        fps = 1000.0 / total_ms if total_ms > 0 else 0.0

        prob_no_tumor = 1.0 - prob_tumor
        pred_class = 1 if prob_tumor >= threshold else 0
        confidence = prob_tumor if pred_class == 1 else prob_no_tumor

        card_cls = "result-tumor" if pred_class == 1 else "result-normal"
        mode_tag = " [Chế độ Demo]" if is_demo_mode else ""
        st.markdown(
            f"""
            <div class="result-card {card_cls}">
                <div class="result-title">{CLASS_LABELS[pred_class]}{mode_tag}</div>
                <div class="result-meta">
                    Ảnh: <b>{input_name}</b> · Độ tin cậy: <b>{confidence * 100:.2f}%</b> ·
                    Ngưỡng quyết định: <code>{threshold:.2f}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Xác suất Tumor (nhãn 1)", f"{prob_tumor * 100:.2f}%")
        m2.metric("Xác suất No Tumor (nhãn 0)", f"{prob_no_tumor * 100:.2f}%")
        m3.metric("Thời gian / Tốc độ", f"{total_ms:.1f} ms ({fps:.1f} FPS)")
        crop_status = (
            "Không bật"
            if not enable_crop
            else ("Thành công" if cropped_ok else "Fallback (giữ ảnh gốc)")
        )
        m4.metric("Trạng thái Crop", crop_status)

        if enable_crop and not cropped_ok:
            st.warning(
                "Contour không đạt ngưỡng tối thiểu nên hệ thống tự kích hoạt cơ chế fallback giữ nguyên ảnh gốc trước khi resize."
            )

        st.markdown("#### Kết quả phân tích trực quan")
        n_cols = 4 if enable_segmentation else 3
        vis_cols = st.columns(n_cols)
        orig_h, orig_w = input_bgr.shape[:2]

        with vis_cols[0]:
            st.image(
                pp.to_rgb(input_bgr),
                caption=f"1. Ảnh gốc ({orig_w}×{orig_h})",
                use_container_width=True,
            )
        with vis_cols[1]:
            st.image(
                pp.to_rgb(processed_bgr),
                caption=f"2. Ảnh đầu vào ({pp.IMAGE_SIZE}×{pp.IMAGE_SIZE})",
                use_container_width=True,
            )
        with vis_cols[2]:
            if heatmap is not None:
                cam_img = overlay_heatmap(pp.to_rgb(processed_bgr), heatmap)
                cam_caption = (
                    "3. Heatmap giả lập (Demo)"
                    if is_demo_mode
                    else "3. Grad-CAM Overlay"
                )
                st.image(cam_img, caption=cam_caption, use_container_width=True)
            else:
                st.info("Không tìm thấy lớp tích chập để tạo Grad-CAM.")

        seg_mask = None
        seg_info = None
        if enable_segmentation:
            with vis_cols[3]:
                if pred_class == 1 and heatmap is None:
                    st.info("Mô hình này không có Grad-CAM nên không tách vùng u.")
                elif pred_class == 1:
                    seg_mask, seg_overlay, seg_info = segment_tumor_region(
                        processed_bgr, heatmap=heatmap, cam_threshold=cam_seg_threshold
                    )
                    st.image(
                        seg_overlay,
                        caption=f"4. Tách vùng nghi ngờ u (~{seg_info['area_ratio_pct']}% vùng não)",
                        use_container_width=True,
                    )
                else:
                    st.image(
                        pp.to_rgb(processed_bgr),
                        caption="4. Không phát hiện vùng u (No Tumor)",
                        use_container_width=True,
                    )

        if show_intermediate:
            st.markdown("#### Các ảnh trung gian của từng bước xử lý (Pipeline OpenCV)")
            assert debug is not None
            steps = [
                ("Bước 1: Xám + Gaussian", debug["gray"]),
                ("Bước 2: Threshold + Morph", debug["thresh"]),
                ("Bước 3: Contour & 4 biên", pp.to_rgb(debug["points"])),
                ("Bước 4: Sau Crop vùng não", pp.to_rgb(debug["cropped"])),
            ]
            if enable_clahe and "clahe" in debug:
                steps.append(("Bước 5: CLAHE (LAB)", pp.to_rgb(debug["clahe"])))
            steps.append(
                (f"Bước {len(steps) + 1}: Resize {pp.IMAGE_SIZE}×{pp.IMAGE_SIZE}", pp.to_rgb(processed_bgr))
            )

            if enable_segmentation and pred_class == 1 and seg_mask is not None:
                steps.append(("Mở rộng: Binary Mask", seg_mask))

            step_cols = st.columns(len(steps))
            for col, (title, img_step) in zip(step_cols, steps):
                col.image(img_step, caption=title, use_container_width=True)

            if enable_segmentation and pred_class == 1 and seg_info is not None:
                st.caption(
                    f"Thông số tách vùng mở rộng — Phương pháp: `{seg_info['method']}` | "
                    f"Bounding Box (x, y, w, h): `{seg_info['bbox']}` | "
                    f"Diện tích nghi ngờ: `{seg_info['seg_pixels']}` px (`{seg_info['area_ratio_pct']}%` vùng não)."
                )

        st.markdown(
            """
            <div class="disclaimer-box">
                <b>Lưu ý học thuật:</b> Ứng dụng phục vụ báo cáo đồ án môn Xử lý ảnh số,
                không thay thế chẩn đoán chuyên môn của bác sĩ chẩn đoán hình ảnh.
            </div>
            """,
            unsafe_allow_html=True,
        )


# TAB 2: Đánh giá hàng loạt & Kiểm thử độ bền vững (Mục 2.5)

with tab_batch:
    st.subheader("Phân loại hàng loạt nhiều ảnh MRI")
    batch_files = st.file_uploader(
        "Chọn nhiều ảnh MRI cùng lúc để đánh giá và xuất bảng CSV",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    if batch_files:
        rows = []
        progress = st.progress(0)
        for idx, f in enumerate(batch_files):
            bgr = decode_uploaded_bgr(f.getvalue())
            if bgr is None:
                rows.append(
                    {
                        "Tên file": f.name,
                        "Trạng thái": "Lỗi đọc ảnh",
                        "Crop OK": False,
                        "P(Tumor)": None,
                        "Dự đoán": None,
                        "Thời gian (ms)": None,
                        "FPS": None,
                    }
                )
            else:
                t0 = time.perf_counter()
                proc, ok_crop, _ = pp.preprocess_bgr(
                    bgr,
                    size=pp.IMAGE_SIZE,
                    enable_crop=enable_crop,
                    enable_clahe=enable_clahe,
                )
                p_tumor, _, _ = run_inference(proc, model_bundle=model_bundle, need_gradcam=False)
                ms = (time.perf_counter() - t0) * 1000.0
                pred = 1 if p_tumor >= threshold else 0
                rows.append(
                    {
                        "Tên file": f.name,
                        "Trạng thái": "OK",
                        "Crop OK": ok_crop,
                        "P(Tumor)": round(p_tumor, 4),
                        "Dự đoán": "tumor" if pred == 1 else "no_tumor",
                        "Thời gian (ms)": round(ms, 1),
                        "FPS": round(1000.0 / ms, 1) if ms > 0 else 0.0,
                    }
                )
            progress.progress((idx + 1) / len(batch_files))

        df_batch = pd.DataFrame(rows)
        st.dataframe(df_batch, use_container_width=True, hide_index=True)

        csv_buf = io.StringIO()
        df_batch.to_csv(csv_buf, index=False, encoding="utf-8-sig")
        st.download_button(
            "Tải bảng kết quả CSV",
            data=csv_buf.getvalue().encode("utf-8-sig"),
            file_name="batch_predictions.csv",
            mime="text/csv",
            type="primary",
        )
    else:
        st.caption("Tải lên nhiều ảnh để kiểm tra hàng loạt và xuất kết quả.")

    st.divider()
    st.subheader("Kiểm thử độ bền vững (Mục 2.5 — 5 điều kiện nhiễu)")
    st.caption(
        "Đánh giá độ ổn định của mô hình trên ảnh đang chọn ở Tab 1 dưới 5 nhóm điều kiện: "
        "Góc chụp (±10°, lật ngang), Ánh sáng (-15%, +15%), Nhiễu Gaussian, Mờ Gaussian và Giảm độ phân giải."
    )

    if input_bgr is not None and st.button("Chạy kiểm thử độ bền vững trên ảnh hiện tại", type="primary"):
        base_proc, _, _ = pp.preprocess_bgr(
            input_bgr, size=pp.IMAGE_SIZE, enable_crop=enable_crop, enable_clahe=enable_clahe
        )
        variants = build_robustness_variants(base_proc, seed=pp.SEED)

        rob_rows = []
        base_pred = None

        for start_idx in (0, 5):
            chunk = variants[start_idx : start_idx + 5]
            cols = st.columns(5)
            for col, (group_name, v_name, v_img) in zip(cols, chunk):
                p_t, _, ms = run_inference(v_img, model_bundle=model_bundle, need_gradcam=False)
                pred_lbl = "tumor" if p_t >= threshold else "no_tumor"
                if base_pred is None:
                    base_pred = pred_lbl
                consistent = pred_lbl == base_pred
                rob_rows.append(
                    {
                        "Nhóm điều kiện": group_name,
                        "Biến thể": v_name,
                        "P(Tumor)": round(p_t, 4),
                        "Dự đoán": pred_lbl,
                        "Ổn định so với gốc": "Khớp" if consistent else "Lệch",
                        "Suy luận (ms)": round(ms, 1),
                    }
                )
                col.image(
                    pp.to_rgb(v_img),
                    caption=f"{v_name}\n{pred_lbl} ({p_t * 100:.1f}%)",
                    use_container_width=True,
                )

        n_match = sum(1 for r in rob_rows[1:] if r["Ổn định so với gốc"] == "Khớp")
        consistency_pct = n_match / float(len(rob_rows) - 1) * 100.0
        st.metric("Độ nhất quán dự đoán (Consistency)", f"{consistency_pct:.1f}% ({n_match}/{len(rob_rows) - 1} biến thể)")
        st.dataframe(pd.DataFrame(rob_rows), use_container_width=True, hide_index=True)
    elif input_bgr is None:
        st.caption("Hãy nạp 1 ảnh ở Tab 1 trước khi chạy kiểm thử độ bền vững.")


# TAB 3: Sơ đồ Pipeline tổng thể & Thống kê Dataset 

with tab_eda:
    st.markdown("#### Sơ đồ Pipeline tổng thể hệ thống")
    st.markdown(
        """
        <div class="pipeline-flow">
            <span class="pipeline-node">1. Ảnh MRI đầu vào</span>
            <span class="pipeline-arrow">→</span>
            <span class="pipeline-node">2. Tiền xử lý (Gray + Blur + Crop Contour + Resize 224×224 + Normalize)</span>
            <span class="pipeline-arrow">→</span>
            <span class="pipeline-node">3. Trích đặc trưng &amp; Phân loại (CNN / Transfer Learning)</span>
            <span class="pipeline-arrow">→</span>
            <span class="pipeline-node">4. Grad-CAM &amp; Tách vùng nghi ngờ u</span>
            <span class="pipeline-arrow">→</span>
            <span class="pipeline-node">5. Kết quả (No Tumor / Tumor + Score)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if stats_data is None:
        st.warning("Chưa tìm thấy `data/dataset_stats.json`. Hãy chạy `python preprocess.py` để sinh dữ liệu thống kê.")
    else:
        sp = stats_data["split"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Ảnh gốc hợp lệ", f"{stats_data['raw_image']['total_valid_read']:,}")
        k2.metric("Ảnh trùng MD5 đã lọc", f"{sum(stats_data['deduplication'].values()):,}")
        k3.metric("Tổng ảnh sau tiền xử lý", f"{sp['grand_total_images_after_augment']:,}")
        k4.metric("Tỉ lệ Tumor / No Tumor (Train)", f"{sp['train_tumor_to_no_tumor_ratio']:.2f}")

        st.markdown("#### Bảng phân chia tập dữ liệu (Train / Validation / Test — 2 lớp)")
        table_rows = []
        for s_name in ("train", "val", "test"):
            b = sp["before_augment_binary"][s_name]
            a = sp["after_augment_binary"][s_name]
            table_rows.append(
                {
                    "Tập": s_name,
                    "Trước Aug (no_tumor)": b["per_class"]["no_tumor"],
                    "Trước Aug (tumor)": b["per_class"]["tumor"],
                    "Tổng trước Aug": b["total"],
                    "Tỉ lệ gốc (%)": round(b["ratio_of_original_images"] * 100, 2),
                    "Sau Aug (no_tumor)": a["per_class"]["no_tumor"],
                    "Sau Aug (tumor)": a["per_class"]["tumor"],
                    "Tổng sau Aug": a["total"],
                }
            )
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        fig_candidates = [
            ("Phân bố lớp trước & sau Augmentation", FIGURES_DIR / "class_distribution.png"),
            ("Minh họa bước tiền xử lý — Glioma", FIGURES_DIR / "steps_glioma.png"),
            ("Minh họa bước tiền xử lý — Notumor", FIGURES_DIR / "steps_notumor.png"),
            ("So sánh 3 biến thể tiền xử lý (EDA)", FIGURES_DIR / "eda" / "eda_preprocessing_variants.png"),
            ("Thuộc tính ảnh gốc (EDA)", FIGURES_DIR / "eda" / "eda_image_properties.png"),
        ]
        available_figs = [(title, p) for title, p in fig_candidates if p.exists()]
        if available_figs:
            st.markdown("#### Biểu đồ minh họa từ Pipeline & EDA")
            for title, fig_path in available_figs:
                st.image(str(fig_path), caption=title, use_container_width=True)