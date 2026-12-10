from pathlib import Path

import cv2
import numpy as np
import torch

# THAM SỐ MẶC ĐỊNH (có thể ghi đè từ configs/base.yaml)
PARAMS = {
    "nlm_h": 5,             # độ mạnh khử nhiễu
    "clahe_clip": 2.0,      # độ mạnh tăng tương phản
    "clahe_tile": 8,        # số ô CLAHE mỗi chiều
    "crop_margin": 0.05,    # chừa 5% quanh đầu khi crop
    "aug_rotate": 10,       # xoay ngẫu nhiên ±10 độ
    "aug_flip": 0.5,        # xác suất lật ngang
    "mean": [0.485, 0.456, 0.406],   # chuẩn ImageNet
    "std": [0.229, 0.224, 0.225],
}


def update_params(new_params):
    """Ghi đè tham số, ví dụ: update_params(cfg["preprocess"]["params"])."""
    PARAMS.update(new_params)

# BƯỚC 0: ĐỌC ẢNH -> XÁM 1 KÊNH
def to_gray(img):
    """Nhận đường dẫn, ảnh numpy hoặc ảnh PIL -> ảnh xám uint8."""
    if isinstance(img, (str, Path)):
        gray = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Không đọc được ảnh: {img}")
        return gray

    img = np.asarray(img)
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    elif img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img.astype(np.uint8)

def background_value(gray):
    return int(np.percentile(gray, 1))

# BƯỚC 1: CROP NÃO (Otsu cải tiến) + PAD VUÔNG
def head_mask(gray):
    """Mask vùng đầu: blur -> Otsu hạ ngưỡng -> morphology -> contour lớn nhất."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    otsu_value, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask = cv2.threshold(blur, max(otsu_value * 0.5, 5), 255, cv2.THRESH_BINARY)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_sach = np.zeros_like(mask)
    if contours:
        largest_area = max(cv2.contourArea(c) for c in contours)
        big = [c for c in contours if cv2.contourArea(c) >= 0.05 * largest_area]
        cv2.drawContours(mask_sach, big, -1, 255, cv2.FILLED)
    else:
        mask_sach[:] = 255         
    return mask_sach

def pad_square(img, value):
    h, w = img.shape
    canh = max(h, w)
    top, left = (canh - h) // 2, (canh - w) // 2
    return cv2.copyMakeBorder(img,
                              top, canh - h - top, left, canh - w - left,
                              cv2.BORDER_CONSTANT, value=value)


def buoc1_crop(gray, mask, bg):
    x, y, w, h = cv2.boundingRect(mask)
    mx = int(w * PARAMS["crop_margin"])
    my = int(h * PARAMS["crop_margin"])

    x1, y1 = max(0, x - mx), max(0, y - my)
    x2, y2 = min(gray.shape[1], x + w + mx), min(gray.shape[0], y + h + my)

    cropped = gray[y1:y2, x1:x2]
    return pad_square(cropped, bg)

# BƯỚC 2: RESIZE
def buoc2_resize(img, size):
    interp = cv2.INTER_AREA if img.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interp)

# BƯỚC 3: KHỬ NHIỄU NLM
def buoc3_khu_nhieu(img):
    return cv2.fastNlMeansDenoising(img, None, h=PARAMS["nlm_h"],
                                    templateWindowSize=7, searchWindowSize=21)

# BƯỚC 4: CLAHE
def buoc4_clahe(img):
    tile = PARAMS["clahe_tile"]
    clahe = cv2.createCLAHE(clipLimit=PARAMS["clahe_clip"], tileGridSize=(tile, tile))
    return clahe.apply(img)

# BƯỚC 5: AUGMENTATION 
def buoc5_augment(images, size, bg):
    """Cùng 1 phép xoay/lật cho mọi kênh (quan trọng với mode='multi').
    Thu nhỏ 0.92 khi xoay để góc ảnh không bị cắt mất."""
    goc = float(torch.empty(1).uniform_(-PARAMS["aug_rotate"], PARAMS["aug_rotate"]))
    lat = torch.rand(1).item() < PARAMS["aug_flip"]
    M = cv2.getRotationMatrix2D((size / 2, size / 2), goc, 0.92)

    ket_qua = []
    for img in images:
        out = cv2.warpAffine(img, M, (size, size), borderValue=bg)
        if lat:
            out = cv2.flip(out, 1)
        ket_qua.append(out)
    return ket_qua

# BƯỚC 6: CHUẨN HOÁ -> Tensor[3, H, W]
def buoc6_chuan_hoa(images):
    x = np.stack(images, axis=0).astype(np.float32) / 255.0
    mean = np.array(PARAMS["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.array(PARAMS["std"], dtype=np.float32).reshape(3, 1, 1)
    return torch.from_numpy((x - mean) / std)


# CHẠY BƯỚC 1 -> 4, GIỮ LẠI ẢNH TRUNG GIAN
def _run(img, steps, size):
    out = {}
    gray = to_gray(img)
    out["goc"] = gray
    out["mask"] = head_mask(gray)
    out["bg"] = background_value(gray)

    if "crop" in steps:
        x = buoc1_crop(gray, out["mask"], out["bg"])
    else:
        x = pad_square(gray, out["bg"])
    out["crop"] = x

    x = buoc2_resize(x, size)
    out["resize"] = x

    if "denoise" in steps:
        x = buoc3_khu_nhieu(x)
    out["khu_nhieu"] = x

    if "clahe" in steps:
        x = buoc4_clahe(x)
    out["clahe"] = x
    return out


# HÀM CÔNG KHAI 
def preprocess(img, steps=("crop", "clahe", "denoise"), size=224, train=False,
               mode="gray3"):
    out = _run(img, steps, size)

    if mode == "multi":
        base = out["resize"]
        kenh = [base, buoc4_clahe(base), buoc3_khu_nhieu(base)]
    else:
        kenh = [out["clahe"]] * 3

    if train:
        kenh = buoc5_augment(kenh, size, out["bg"])
    return buoc6_chuan_hoa(kenh)


def intermediates(img, steps=("crop", "clahe", "denoise"), size=224):
    out = _run(img, steps, size)
    out.pop("bg")
    return out
