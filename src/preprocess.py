"""Tiền xử lý Brain Tumor MRI Dataset cho bài toán phân loại nhị phân (Tumor / No Tumor).
Các điểm cần chú ý trong pipeline này:
- Hỗ trợ tự động cả tên thư mục bộ Masoud Nickparvar (notumor/glioma/...).
- Lọc ảnh trùng lặp chính xác bằng MD5 trước khi chia tập (ưu tiên giữ tập Testing để chống data leakage).
- Chia train/val phân tầng (stratified 80/20) theo 4 lớp gốc trước khi gộp thành 2 lớp (no_tumor, tumor)
  và giữ nguyên tên lớp gốc trong tên file để phục vụ phân tích lỗi.
- Crop vùng não trên độ phân giải gốc rồi mới resize 224x224, bổ sung ngưỡng an toàn tránh cắt nhầm nhiễu góc.
- Tùy chọn tăng cường tương phản CLAHE (phục vụ thực nghiệm so sánh & ablation).
- Chỉ augment tập train theo tỉ lệ cân bằng lớp (mặc định 4 bản/ảnh tumor, 10 bản/ảnh no_tumor -> ~25.900 ảnh train
  trên bộ Masoud), không lật dọc, xoay tối đa ±10 độ.
- Đọc/ghi ảnh an toàn với đường dẫn tiếng Việt (Unicode) và ảnh 1 kênh / 4 kênh / 16-bit.
- Tách hàm `preprocess_bgr()` dùng chung trực tiếp cho web demo Streamlit và kiểm thử độ bền vững.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

IMAGE_SIZE = 224
VAL_RATIO = 0.2
SEED = 42
JPEG_QUALITY = 95

CROP_THRESHOLD = 45
CROP_MARGIN_RATIO = 0.02
CROP_MIN_MARGIN_PX = 6
CROP_MIN_AREA_RATIO = 0.05
CROP_MIN_SIDE_RATIO = 0.25
CROP_MIN_SIDE_PX = 32

MAX_ROTATION_DEG = 10.0

# Tỉ lệ nhân ảnh mặc định cho tập train (bao gồm 1 ảnh gốc đã xử lý):
# Trên bộ Masoud (~3.294 ảnh train tumor, ~1.276 ảnh train no_tumor):
# 3.294 * 4 = 13.176 (tumor) và 1.276 * 10 = 12.760 (no_tumor) -> ~25.936 ảnh train cân bằng (~50.8% / 49.2%).
DEFAULT_TUMOR_COPIES = 4
DEFAULT_NO_TUMOR_COPIES = 10

RAW_CLASSES = ("glioma", "meningioma", "pituitary", "notumor")
RAW_CLASS_ALIASES = {
    "glioma": ("glioma", "glioma_tumor"),
    "meningioma": ("meningioma", "meningioma_tumor"),
    "pituitary": ("pituitary", "pituitary_tumor"),
    "notumor": ("notumor", "no_tumor"),
}
BINARY_CLASSES = ("no_tumor", "tumor")
RAW_TO_BINARY = {
    "glioma": "tumor",
    "meningioma": "tumor",
    "pituitary": "tumor",
    "notumor": "no_tumor",
}
RAW_CLASS_MEANING = {
    "glioma": "U thần kinh đệm (glioma) -> tumor",
    "meningioma": "U màng não (meningioma) -> tumor",
    "pituitary": "U tuyến yên (pituitary) -> tumor",
    "notumor": "Không có khối u (notumor) -> no_tumor",
}
BINARY_CLASS_MEANING = {
    "no_tumor": "Không có khối u (nhãn 0)",
    "tumor": "Có khối u não: gồm glioma, meningioma, pituitary (nhãn 1)",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_dataset_root(raw_root: Path) -> Path:
    """Tìm thư mục chứa đồng thời Training/ và Testing/."""
    if not raw_root.exists():
        raise FileNotFoundError(
            f"Thư mục nguồn không tồn tại: {raw_root}. "
            "Hãy tải Brain Tumor MRI Dataset vào data/raw."
        )
    for directory in [raw_root, *sorted(raw_root.rglob("*"))]:
        if not directory.is_dir():
            continue
        names = {child.name for child in directory.iterdir() if child.is_dir()}
        if "Training" in names and "Testing" in names:
            return directory
    raise FileNotFoundError(
        f"Không thấy thư mục Training/ và Testing/ trong {raw_root}. "
        "Hãy kiểm tra lại cấu trúc giải nén của dataset."
    )


def resolve_class_dir(split_dir: Path, canonical_class: str) -> Path:
    """Tìm thư mục lớp tương ứng (hỗ trợ cả bộ Masoud và bộ SARTAJ gốc)."""
    lower_map = {child.name.lower(): child for child in split_dir.iterdir() if child.is_dir()}
    for alias in RAW_CLASS_ALIASES[canonical_class]:
        if alias in lower_map:
            return lower_map[alias]
    raise FileNotFoundError(
        f"Thiếu thư mục lớp '{canonical_class}' (hoặc alias {RAW_CLASS_ALIASES[canonical_class]}) "
        f"trong {split_dir}"
    )


def list_images(class_dir: Path) -> list[Path]:
    files = [
        path
        for path in class_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files, key=lambda path: path.name.lower())


def file_md5(path: Path) -> str:
    hasher = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_bgr_uint8(image: np.ndarray | None) -> np.ndarray | None:
    """Chuẩn hóa mảng ảnh bất kỳ (gray, BGRA, 16-bit, float) về BGR uint8 (3 kênh)."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return None
    if image.ndim < 2 or image.shape[0] < 16 or image.shape[1] < 16:
        return None

    arr = image
    if arr.dtype == np.uint16:
        arr = (arr / 257.0).round().clip(0, 255).astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.floating):
        arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        max_val = float(arr.max()) if arr.size else 0.0
        if max_val <= 1.0:
            arr = (arr * 255.0).round().clip(0, 255).astype(np.uint8)
        else:
            arr = arr.round().clip(0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = arr.clip(0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 1:
            return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
        if channels == 3:
            return arr.copy()
        if channels == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return None


def read_bgr(path: Path) -> np.ndarray | None:
    """Đọc ảnh an toàn với đường dẫn Unicode trên Windows."""
    try:
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if raw_bytes.size == 0:
        return None
    decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    return ensure_bgr_uint8(decoded)


def save_jpeg(path: Path, image: np.ndarray) -> None:
    """Ghi ảnh JPEG an toàn với đường dẫn Unicode trên Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise OSError(f"Không mã hóa được ảnh JPEG: {path}")
    encoded.tofile(str(path))


def _build_debug(
    image: np.ndarray,
    gray: np.ndarray,
    thresh: np.ndarray,
    contour: np.ndarray | None,
    cropped: np.ndarray,
    points: tuple | None = None,
) -> dict:
    contour_view = image.copy()
    point_view = image.copy()
    if contour is not None:
        thickness = max(2, min(image.shape[:2]) // 120)
        radius = max(4, min(image.shape[:2]) // 55)
        cv2.drawContours(contour_view, [contour], -1, (0, 255, 255), thickness)
        point_view = contour_view.copy()
        if points is not None:
            colors = ((0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 0))
            for point, color in zip(points, colors):
                cv2.circle(point_view, (int(point[0]), int(point[1])), radius, color, -1)
    return {
        "gray": gray,
        "thresh": thresh,
        "contour": contour_view,
        "points": point_view,
        "cropped": cropped,
    }


def crop_brain(image: np.ndarray, with_debug: bool = False) -> tuple[np.ndarray, bool, dict | None]:
    """Cắt vùng não theo contour lớn nhất. Trả về ảnh gốc nếu contour không hợp lệ."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(gray, CROP_THRESHOLD, 255, cv2.THRESH_BINARY)
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        debug = _build_debug(image, gray, thresh, None, image) if with_debug else None
        return image.copy(), False, debug

    contour = max(contours, key=cv2.contourArea)
    area_ratio = cv2.contourArea(contour) / float(height * width)
    if area_ratio < CROP_MIN_AREA_RATIO:
        debug = _build_debug(image, gray, thresh, contour, image) if with_debug else None
        return image.copy(), False, debug

    left = tuple(contour[contour[:, :, 0].argmin()][0])
    right = tuple(contour[contour[:, :, 0].argmax()][0])
    top = tuple(contour[contour[:, :, 1].argmin()][0])
    bottom = tuple(contour[contour[:, :, 1].argmax()][0])

    margin = max(CROP_MIN_MARGIN_PX, int(round(min(height, width) * CROP_MARGIN_RATIO)))
    x1 = max(0, int(left[0]) - margin)
    y1 = max(0, int(top[1]) - margin)
    x2 = min(width, int(right[0]) + margin)
    y2 = min(height, int(bottom[1]) + margin)

    crop_w = x2 - x1
    crop_h = y2 - y1
    valid_crop = (
        crop_w >= CROP_MIN_SIDE_PX
        and crop_h >= CROP_MIN_SIDE_PX
        and (crop_w / float(width)) >= CROP_MIN_SIDE_RATIO
        and (crop_h / float(height)) >= CROP_MIN_SIDE_RATIO
    )

    if valid_crop:
        cropped = image[y1:y2, x1:x2].copy()
        cropped_ok = True
    else:
        cropped = image.copy()
        cropped_ok = False

    debug = (
        _build_debug(image, gray, thresh, contour, cropped, (left, right, top, bottom))
        if with_debug
        else None
    )
    return cropped, cropped_ok, debug


def apply_clahe_bgr(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Tăng cường tương phản cục bộ bằng CLAHE trên kênh sáng L (không gian LAB)."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)
    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def resize_image(image: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    height, width = image.shape[:2]
    interpolation = cv2.INTER_AREA if height > size or width > size else cv2.INTER_CUBIC
    return cv2.resize(image, (size, size), interpolation=interpolation)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Chuẩn hóa về [0, 1] dạng float32. Dùng lúc train/predict, không lưu vào JPEG."""
    return image.astype(np.float32) / 255.0


def preprocess_bgr(
    image: np.ndarray,
    size: int = IMAGE_SIZE,
    enable_crop: bool = True,
    enable_clahe: bool = False,
    with_debug: bool = False,
) -> tuple[np.ndarray, bool, dict | None]:
    """Pipeline tiền xử lý dùng chung cho tạo dataset, Streamlit demo và ablation test.

    Args:
        image: Ảnh đầu vào BGR (hoặc gray/BGRA/16-bit).
        size: Kích thước đầu ra (mặc định 224x224).
        enable_crop: Bật/tắt bước cắt viền đen theo contour.
        enable_clahe: Bật/tắt bước tăng cường tương phản CLAHE.
        with_debug: Trả về dict các ảnh trung gian để hiển thị lên web/báo cáo.

    Returns:
        (processed_bgr, cropped_ok, debug_dict)
    """
    bgr = ensure_bgr_uint8(image)
    if bgr is None:
        raise ValueError("Ảnh đầu vào không hợp lệ hoặc quá nhỏ (< 16x16).")

    debug = None
    if enable_crop:
        working, cropped_ok, debug = crop_brain(bgr, with_debug=with_debug)
    else:
        working = bgr.copy()
        cropped_ok = False
        if with_debug:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            debug = _build_debug(bgr, gray, np.zeros_like(gray), None, working)

    if enable_clahe:
        working = apply_clahe_bgr(working)
        if with_debug and debug is not None:
            debug["clahe"] = working.copy()

    resized = resize_image(working, size=size)
    if with_debug and debug is not None:
        debug["resized"] = resized.copy()
    return resized, cropped_ok, debug


def augment_image(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tăng cường ảnh MRI hợp lý về mặt y khoa: không lật dọc, xoay nhẹ ±10 độ."""
    height, width = image.shape[:2]
    angle = float(rng.uniform(-MAX_ROTATION_DEG, MAX_ROTATION_DEG))
    scale = float(rng.uniform(0.95, 1.05))
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, scale)
    matrix[0, 2] += float(rng.uniform(-0.04, 0.04) * width)
    matrix[1, 2] += float(rng.uniform(-0.04, 0.04) * height)

    warped = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    if rng.random() < 0.5:
        warped = cv2.flip(warped, 1)

    arr = warped.astype(np.float32)
    brightness = float(rng.uniform(0.88, 1.12))
    contrast = float(rng.uniform(0.92, 1.08))
    mean_val = float(arr.mean())
    arr = (arr - mean_val) * contrast + mean_val
    arr = arr * brightness

    if rng.random() < 0.25:
        sigma = float(rng.uniform(2.0, 6.0))
        arr = arr + rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)

    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_step_figure(
    raw_class: str,
    original: np.ndarray,
    debug: dict,
    resized: np.ndarray,
    enable_clahe: bool,
    out_path: Path,
) -> None:
    panels = [
        (to_rgb(original), "1. Ảnh gốc"),
        (debug["gray"], "2. Xám + Gaussian"),
        (debug["thresh"], "3. Threshold + Morph"),
        (to_rgb(debug["points"]), "4. Contour + 4 biên"),
        (to_rgb(debug["cropped"]), "5. Sau crop"),
    ]
    if enable_clahe and "clahe" in debug:
        panels.append((to_rgb(debug["clahe"]), "6. CLAHE"))
        panels.append((to_rgb(resized), f"7. Resize {IMAGE_SIZE}x{IMAGE_SIZE}"))
    else:
        panels.append((to_rgb(resized), f"6. Resize {IMAGE_SIZE}x{IMAGE_SIZE}"))

    figure, axes = plt.subplots(1, len(panels), figsize=(2.7 * len(panels), 3.4))
    for axis, (panel, title) in zip(axes, panels):
        axis.imshow(panel, cmap="gray" if panel.ndim == 2 else None)
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    figure.suptitle(f"Tiền xử lý — {RAW_CLASS_MEANING[raw_class]}", fontsize=11)
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def save_augment_figure(title: str, images: list[np.ndarray], out_path: Path) -> None:
    count = len(images)
    cols = min(5, count)
    rows = int(np.ceil(count / cols))
    figure, axes = plt.subplots(rows, cols, figsize=(2.5 * cols, 2.5 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, axis in enumerate(axes_flat):
        if idx < count:
            axis.imshow(to_rgb(images[idx]))
            axis.set_title("Gốc đã xử lý" if idx == 0 else f"Aug {idx}", fontsize=9)
        axis.axis("off")
    figure.suptitle(title, fontsize=11)
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def save_distribution_figure(stats: dict, out_path: Path) -> None:
    """Vẽ biểu đồ phân bố lớp trước và sau gộp + augmentation."""
    before_bin = stats["counts_before_binary"]
    after_bin = stats["counts_after_binary"]
    splits = ("train", "val", "test")

    x = np.arange(len(splits))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, data, title in [
        (ax1, before_bin, "Trước Augmentation (2 lớp)"),
        (ax2, after_bin, "Sau Augmentation (2 lớp)"),
    ]:
        no_tumor_vals = [data[s]["no_tumor"] for s in splits]
        tumor_vals = [data[s]["tumor"] for s in splits]
        b1 = ax.bar(x - width / 2, no_tumor_vals, width, label="no_tumor", color="#5B84B1")
        b2 = ax.bar(x + width / 2, tumor_vals, width, label="tumor", color="#FC766A")
        ax.set_xticks(x)
        ax.set_xticklabels(["Train", "Validation", "Test"])
        ax.set_ylabel("Số lượng ảnh")
        ax.set_title(title)
        ax.legend()
        ax.bar_label(b1, padding=2, fontsize=8)
        ax.bar_label(b2, padding=2, fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def split_training(
    files: list[Path],
    val_ratio: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    if not files:
        return [], []
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(files))
    shuffled = [files[int(index)] for index in order]
    val_count = int(round(len(shuffled) * val_ratio))
    if len(shuffled) >= 2:
        val_count = max(1, min(len(shuffled) - 1, val_count))
    return shuffled[val_count:], shuffled[:val_count]


def deduplicate_records(
    testing_by_class: dict[str, list[Path]],
    training_by_class: dict[str, list[Path]],
) -> tuple[dict[str, list[Path]], dict[str, list[Path]], dict[str, int]]:
    """Loại ảnh trùng chính xác theo MD5. Ưu tiên giữ tập Testing để chống rò rỉ dữ liệu."""
    seen_hashes: set[str] = set()
    dedup_stats = {
        "removed_within_testing": 0,
        "removed_train_leaking_test": 0,
        "removed_within_training": 0,
    }

    clean_test: dict[str, list[Path]] = {c: [] for c in RAW_CLASSES}
    test_hashes: set[str] = set()
    for raw_class in RAW_CLASSES:
        for path in testing_by_class[raw_class]:
            digest = file_md5(path)
            if digest in seen_hashes:
                dedup_stats["removed_within_testing"] += 1
                continue
            seen_hashes.add(digest)
            test_hashes.add(digest)
            clean_test[raw_class].append(path)

    clean_train: dict[str, list[Path]] = {c: [] for c in RAW_CLASSES}
    for raw_class in RAW_CLASSES:
        for path in training_by_class[raw_class]:
            digest = file_md5(path)
            if digest in test_hashes:
                dedup_stats["removed_train_leaking_test"] += 1
                continue
            if digest in seen_hashes:
                dedup_stats["removed_within_training"] += 1
                continue
            seen_hashes.add(digest)
            clean_train[raw_class].append(path)

    return clean_test, clean_train, dedup_stats


def build_splits(
    dataset_root: Path,
    limit: int | None,
    dedup: bool,
) -> tuple[dict[str, list[tuple[str, Path]]], dict[str, int]]:
    """Đọc ảnh theo 4 lớp gốc, lọc trùng (nếu bật) và chia stratified train/val/test."""
    testing_by_class: dict[str, list[Path]] = {}
    training_by_class: dict[str, list[Path]] = {}

    for raw_class in RAW_CLASSES:
        train_dir = resolve_class_dir(dataset_root / "Training", raw_class)
        test_dir = resolve_class_dir(dataset_root / "Testing", raw_class)
        training_files = list_images(train_dir)
        testing_files = list_images(test_dir)
        if limit is not None:
            training_files = training_files[:limit]
            testing_files = testing_files[:limit]
        training_by_class[raw_class] = training_files
        testing_by_class[raw_class] = testing_files

    if dedup:
        testing_by_class, training_by_class, dedup_stats = deduplicate_records(
            testing_by_class, training_by_class
        )
    else:
        dedup_stats = {
            "removed_within_testing": 0,
            "removed_train_leaking_test": 0,
            "removed_within_training": 0,
        }

    splits: dict[str, list[tuple[str, Path]]] = {"train": [], "val": [], "test": []}
    for class_idx, raw_class in enumerate(RAW_CLASSES):
        train_files, val_files = split_training(
            training_by_class[raw_class], VAL_RATIO, SEED + class_idx
        )
        splits["train"].extend((raw_class, p) for p in train_files)
        splits["val"].extend((raw_class, p) for p in val_files)
        splits["test"].extend((raw_class, p) for p in testing_by_class[raw_class])

    return splits, dedup_stats


def empty_counts(class_names: tuple[str, ...]) -> dict[str, dict[str, int]]:
    return {split: {name: 0 for name in class_names} for split in ("train", "val", "test")}


def write_split(
    records: list[tuple[str, Path]],
    split_name: str,
    output_root: Path,
    augment: bool,
    enable_crop: bool,
    enable_clahe: bool,
    copies_per_binary_class: dict[str, int],
    stats: dict,
) -> None:
    grouped: dict[str, list[Path]] = {c: [] for c in RAW_CLASSES}
    for raw_class, path in records:
        grouped[raw_class].append(path)

    for class_index, raw_class in enumerate(RAW_CLASSES):
        binary_class = RAW_TO_BINARY[raw_class]
        n_copies = copies_per_binary_class[binary_class] if augment else 1
        class_files = grouped[raw_class]

        for image_index, path in enumerate(
            tqdm(class_files, desc=f"{split_name}/{binary_class} ({raw_class})")
        ):
            original = read_bgr(path)
            if original is None:
                stats["failed_reads"].append(str(path))
                continue

            orig_h, orig_w = original.shape[:2]
            stats["raw_sizes"].append((orig_w, orig_h))
            stats["extensions"][path.suffix.lower()] += 1

            resized, cropped_ok, _ = preprocess_bgr(
                original,
                size=IMAGE_SIZE,
                enable_crop=enable_crop,
                enable_clahe=enable_clahe,
                with_debug=False,
            )
            if enable_crop and not cropped_ok:
                stats["crop_fallbacks"] += 1

            destination = output_root / split_name / binary_class
            stem = f"{raw_class}_{image_index:04d}"
            save_jpeg(destination / f"{stem}.jpg", resized)
            stats["counts_after_raw"][split_name][raw_class] += 1
            stats["counts_after_binary"][split_name][binary_class] += 1

            if not augment or n_copies <= 1:
                continue

            for copy_index in range(1, n_copies):
                rng = np.random.default_rng(
                    SEED + class_index * 1_000_000 + image_index * 100 + copy_index
                )
                aug_img = augment_image(resized, rng)
                save_jpeg(destination / f"{stem}_aug{copy_index:02d}.jpg", aug_img)
                stats["counts_after_raw"][split_name][raw_class] += 1
                stats["counts_after_binary"][split_name][binary_class] += 1


def make_figures(
    dataset_root: Path,
    figure_root: Path,
    enable_crop: bool,
    enable_clahe: bool,
    copies_per_binary_class: dict[str, int],
) -> None:
    training = dataset_root / "Training"
    for raw_class in RAW_CLASSES:
        class_dir = resolve_class_dir(training, raw_class)
        files = list_images(class_dir)
        sample_img = None
        for path in files:
            sample_img = read_bgr(path)
            if sample_img is not None:
                break
        if sample_img is None:
            continue

        resized, _ok, debug = preprocess_bgr(
            sample_img,
            size=IMAGE_SIZE,
            enable_crop=enable_crop,
            enable_clahe=enable_clahe,
            with_debug=True,
        )
        assert debug is not None
        save_step_figure(
            raw_class,
            sample_img,
            debug,
            resized,
            enable_clahe=enable_clahe,
            out_path=figure_root / f"steps_{raw_class}.png",
        )

        if raw_class in ("glioma", "notumor"):
            binary_class = RAW_TO_BINARY[raw_class]
            n_copies = copies_per_binary_class[binary_class]
            copies = [resized]
            for copy_index in range(1, n_copies):
                rng = np.random.default_rng(SEED + copy_index)
                copies.append(augment_image(resized, rng))
            save_augment_figure(
                f"Augmentation ({n_copies} bản) — lớp {binary_class} (mẫu {raw_class})",
                copies,
                figure_root / f"augmentation_{binary_class}_{raw_class}.png",
            )


def summarize(
    stats: dict,
    dedup_stats: dict[str, int],
    enable_crop: bool,
    enable_clahe: bool,
    copies_per_binary_class: dict[str, int],
    output_path: Path,
) -> dict:
    widths = [size[0] for size in stats["raw_sizes"]]
    heights = [size[1] for size in stats["raw_sizes"]]
    before_bin = stats["counts_before_binary"]
    after_bin = stats["counts_after_binary"]
    before_raw = stats["counts_before_raw"]
    after_raw = stats["counts_after_raw"]

    original_total = max(1, sum(sum(split.values()) for split in before_bin.values()))

    def pack_split(counts: dict, include_ratio: bool = False) -> dict:
        packed = {}
        for split_name, class_counts in counts.items():
            total = sum(class_counts.values())
            entry = {"per_class": class_counts, "total": total}
            if include_ratio:
                entry["ratio_of_original_images"] = round(total / original_total, 4)
            packed[split_name] = entry
        return packed

    train_tumor = after_bin["train"]["tumor"]
    train_no_tumor = after_bin["train"]["no_tumor"]
    balance_ratio = round(train_tumor / train_no_tumor, 4) if train_no_tumor > 0 else None

    report = {
        "dataset": "Brain Tumor MRI Dataset (Merged Binary Classification)",
        "author": "Masoud Nickparvar",
        "source": "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset",
        "license": "CC BY 4.0",
        "task": "Phân loại nhị phân (Binary Classification): no_tumor (0) vs tumor (1)",
        "binary_classes": BINARY_CLASS_MEANING,
        "original_4_classes_mapping": RAW_CLASS_MEANING,
        "deduplication": dedup_stats,
        "raw_image": {
            "total_valid_read": len(stats["raw_sizes"]),
            "formats": dict(stats["extensions"]),
            "width_px": (
                {"min": int(min(widths)), "median": int(np.median(widths)), "max": int(max(widths))}
                if widths
                else {}
            ),
            "height_px": (
                {"min": int(min(heights)), "median": int(np.median(heights)), "max": int(max(heights))}
                if heights
                else {}
            ),
            "note": "Kích thước & kênh màu gốc không đồng nhất. File đầu ra chuẩn hóa thành JPEG 224x224, 3 kênh BGR uint8.",
        },
        "output_image": {
            "width": IMAGE_SIZE,
            "height": IMAGE_SIZE,
            "format": "jpg",
            "channels": 3,
            "jpeg_quality": JPEG_QUALITY,
        },
        "preprocessing": {
            "enable_crop": enable_crop,
            "crop_method": (
                "Gaussian blur 5x5, ngưỡng nhị phân 45, erode 2, dilate 2, contour lớn nhất, "
                f"margin {int(CROP_MARGIN_RATIO*100)}% (tối thiểu {CROP_MIN_MARGIN_PX}px), "
                f"fallback nếu diện tích < {int(CROP_MIN_AREA_RATIO*100)}% hoặc cạnh < {int(CROP_MIN_SIDE_RATIO*100)}% ảnh gốc."
            ),
            "crop_fallbacks": stats["crop_fallbacks"],
            "enable_clahe": enable_clahe,
            "normalize": "Lưu dạng uint8 [0, 255]. Khi đưa vào model gọi normalize_image() để chia 255.0 về [0, 1].",
        },
        "split": {
            "seed": SEED,
            "rule": (
                "Lọc trùng MD5 ưu tiên giữ nguyên tập Testing làm test. "
                "Chia stratified 80% train / 20% val theo từng lớp gốc trong Training trước khi gộp thành 2 lớp và augment."
            ),
            "val_ratio_inside_training": VAL_RATIO,
            "before_augment_binary": pack_split(before_bin, include_ratio=True),
            "after_augment_binary": pack_split(after_bin, include_ratio=False),
            "before_augment_raw_4_classes": pack_split(before_raw, include_ratio=False),
            "after_augment_raw_4_classes": pack_split(after_raw, include_ratio=False),
            "grand_total_images_after_augment": sum(sum(s.values()) for s in after_bin.values()),
            "train_tumor_to_no_tumor_ratio": balance_ratio,
        },
        "augmentation": {
            "applied_to": "train",
            "copies_per_binary_class_including_original": copies_per_binary_class,
            "rotation_deg": [-MAX_ROTATION_DEG, MAX_ROTATION_DEG],
            "horizontal_flip_probability": 0.5,
            "vertical_flip": False,
            "scale": [0.95, 1.05],
            "shift_fraction": 0.04,
            "brightness": [0.88, 1.12],
            "contrast": [0.92, 1.08],
            "gaussian_noise_prob": 0.25,
            "reason": "Nhân ảnh cân bằng 2 lớp đạt >20.000 ảnh train mà vẫn giữ tính hợp lý giải phẫu (không lật dọc, xoay nhẹ).",
        },
        "failed_reads": stats["failed_reads"],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def clean_output_splits(output_root: Path) -> None:
    """Xóa sạch các thư mục train/val/test cũ trước khi ghi mới để tránh lẫn ảnh giữa các lần chạy."""
    for split_name in ("train", "val", "test"):
        split_dir = output_root / split_name
        if split_dir.exists():
            shutil.rmtree(split_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tiền xử lý, gộp 2 lớp (no_tumor/tumor) và cân bằng dữ liệu Brain Tumor MRI Dataset"
    )
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--figures", type=Path, default=Path("data/figures"))
    parser.add_argument("--stats", type=Path, default=Path("data/dataset_stats.json"))
    parser.add_argument(
        "--tumor-copies",
        type=int,
        default=DEFAULT_TUMOR_COPIES,
        help="Số bản mỗi ảnh train lớp tumor (gồm ảnh gốc).",
    )
    parser.add_argument(
        "--no-tumor-copies",
        type=int,
        default=DEFAULT_NO_TUMOR_COPIES,
        help="Số bản mỗi ảnh train lớp no_tumor (gồm ảnh gốc).",
    )
    parser.add_argument(
        "--no-crop",
        action="store_true",
        help="Tắt bước crop contour (dùng cho thí nghiệm ablation).",
    )
    parser.add_argument(
        "--clahe",
        action="store_true",
        help="Bật bước tăng cường tương phản CLAHE.",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Tắt lọc ảnh trùng MD5.",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Không xóa thư mục output cũ trước khi ghi.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Chỉ lấy N ảnh mỗi lớp gốc để test nhanh.",
    )
    args = parser.parse_args()

    if args.tumor_copies < 1 or args.no_tumor_copies < 1:
        raise ValueError("--tumor-copies và --no-tumor-copies phải >= 1.")

    enable_crop = not args.no_crop
    enable_clahe = args.clahe
    copies_per_binary_class = {
        "tumor": args.tumor_copies,
        "no_tumor": args.no_tumor_copies,
    }

    dataset_root = find_dataset_root(args.raw)
    splits, dedup_stats = build_splits(dataset_root, args.limit, dedup=not args.no_dedup)

    if not args.no_clean:
        clean_output_splits(args.output)

    stats = {
        "raw_sizes": [],
        "extensions": defaultdict(int),
        "crop_fallbacks": 0,
        "failed_reads": [],
        "counts_before_raw": empty_counts(RAW_CLASSES),
        "counts_after_raw": empty_counts(RAW_CLASSES),
        "counts_before_binary": empty_counts(BINARY_CLASSES),
        "counts_after_binary": empty_counts(BINARY_CLASSES),
    }
    for split_name, records in splits.items():
        for raw_class, _path in records:
            stats["counts_before_raw"][split_name][raw_class] += 1
            stats["counts_before_binary"][split_name][RAW_TO_BINARY[raw_class]] += 1

    print(f"Dataset: {dataset_root}")
    print(f"Cấu hình: crop={enable_crop}, clahe={enable_clahe}, copies={copies_per_binary_class}")
    make_figures(dataset_root, args.figures, enable_crop, enable_clahe, copies_per_binary_class)

    for split_name, records in splits.items():
        write_split(
            records=records,
            split_name=split_name,
            output_root=args.output,
            augment=(split_name == "train"),
            enable_crop=enable_crop,
            enable_clahe=enable_clahe,
            copies_per_binary_class=copies_per_binary_class,
            stats=stats,
        )

    save_distribution_figure(stats, args.figures / "class_distribution.png")
    report = summarize(
        stats,
        dedup_stats,
        enable_crop=enable_crop,
        enable_clahe=enable_clahe,
        copies_per_binary_class=copies_per_binary_class,
        output_path=args.stats,
    )
    print(json.dumps(report["split"], ensure_ascii=False, indent=2))
    print(f"Đã ghi ảnh vào: {args.output}")
    print(f"Đã ghi thống kê vào: {args.stats}")
    print(f"Đã ghi hình minh họa vào: {args.figures}")


if __name__ == "__main__":
    main()