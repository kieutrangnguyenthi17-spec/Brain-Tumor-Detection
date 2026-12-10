# Bàn giao: Dữ liệu & Tiền xử lý (Trang → Trâm)

Tài liệu này tóm tắt những gì Trang đã hoàn thành ở **Giai đoạn 1–2**, các quyết định đã chốt, cách Trâm dùng kết quả để huấn luyện mô hình, và những điểm hai bên cần thống nhất để web demo, phân tích lỗi và báo cáo khớp với nhau.

---

## 1. Đã hoàn thành

| File | Vị trí | Nội dung |
|---|---|---|
| `eda.ipynb` | `notebooks/` | Thống kê kích thước, tỉ lệ khung hình, viền đen, độ sáng; lọc trùng pHash; chia tập |
| `splits.csv` | `data/` | Nguồn sự thật duy nhất về chia dữ liệu (5 cột) |
| `preprocess.py` | `src/common/` | `preprocess()` và `intermediates()` đúng interface đã chốt |
| `dataset.py` | `src/common/` | `BrainMRIDataset`, `build_loaders()`, xử lý lệch lớp |
| `base.yaml` | `configs/` | Config mặc định (pipeline đầy đủ, thí nghiệm E5) |

Cần có file rỗng `src/__init__.py` và `src/common/__init__.py` để import được.

Kiểm tra nhanh từ thư mục gốc repo:

```bash
pip install -r requirements.txt
python -m src.common.dataset
```

Kết quả đúng: in ra số ảnh mỗi nhãn, `pos_weight`, và `Batch: (32, 3, 224, 224)`.

---

## 2. Dữ liệu (`data/splits.csv`)

**Cột:** `filepath, label4, label_bin, split, phash`

- `label_bin`: 0 = no_tumor, 1 = tumor (gộp glioma + meningioma + pituitary). **Model dùng cột này.**
- `label4`: giữ lại để phân tích lỗi theo loại u, không dùng khi train.
- `filepath`: đường dẫn tương đối tính từ thư mục gốc repo.

**Quy trình:** 3.264 ảnh gốc → loại 435 ảnh trùng pHash (trùng tuyệt đối) → **2.829 ảnh** → chia phân tầng 70/15/15, `seed = 42`.

| Tập | Tổng | no_tumor (0) | tumor (1) |
|---|---|---|---|
| train | 1.979 | 217 | 1.762 |
| val | 425 | 46 | 379 |
| test | 425 | 46 | 379 |

**Hạn chế đã biết (ghi vào báo cáo):**

1. **Lệch lớp khoảng 1:8.** Lớp no_tumor mất nhiều ảnh nhất khi lọc trùng (500 → 309).
2. **Tập test chỉ có 46 ảnh không u.** Sai 1 ảnh làm specificity giảm khoảng 2,2%, nên cần chạy nhiều seed và báo cáo khoảng tin cậy.
3. **Chỉ lọc trùng tuyệt đối.** Vẫn còn khoảng 258 cặp ảnh gần trùng (khác ≤ 4 bit pHash) nằm ở hai tập khác nhau. Kết quả trên test có thể cao hơn thực tế một chút. Nhóm chấp nhận hạn chế này và ghi rõ trong báo cáo.
4. **Lớp no_tumor có lẫn một số ảnh CT** (không phải MRI). Model có thể học "loại ảnh" thay vì học khối u, nên cần kiểm tra bằng Grad-CAM.

---

## 3. Pipeline tiền xử lý (`src/common/preprocess.py`)

Thứ tự cố định:

```
ảnh xám
 → (1) crop não + pad vuông     bật/tắt: "crop"
 → (2) resize 224×224           luôn chạy
 → (3) khử nhiễu NLM            bật/tắt: "denoise"
 → (4) CLAHE                    bật/tắt: "clahe"
 → (5) augmentation             chỉ khi train=True
 → (6) chuẩn hoá ImageNet       luôn chạy  → Tensor[3, 224, 224]
```

`steps` chỉ **bật/tắt** bước 1, 3, 4. Thứ tự tuple không ảnh hưởng đến thứ tự xử lý.

**Các quyết định đã chốt và lý do:**

| Bước | Lựa chọn | Lý do |
|---|---|---|
| Crop | Otsu hạ ngưỡng 0,5× + morphology + giữ mọi vùng ≥ 5% vùng lớn nhất | Otsu thường bị rỗng ở ảnh T1 não tối; đầu có thể bị khe tối chia thành nhiều mảnh |
| Pad vuông | Pad bằng màu nền (phân vị 1% của ảnh gốc) | Resize thẳng làm méo hình dạng khối u; pad đen gây vệt ở ảnh nền xám |
| Resize | Đặt **trước** NLM và CLAHE | Tham số lọc có ý nghĩa như nhau trên mọi ảnh; NLM chạy nhanh hơn |
| Khử nhiễu | NLM, `h = 5` | `h = 7` làm mịn quá tay, mất kết cấu khối u |
| Tăng tương phản | CLAHE `clip = 2.0`, `tile = 8` | HE gây bão hoà sọ và loang lổ nền |
| Augmentation | Xoay ±10° (thu nhỏ 0,92), lật ngang 50% | Não gần đối xứng trái–phải; **không lật dọc** |
| Đầu vào 3 kênh | Lặp ảnh xám 3 lần + mean/std ImageNet | Khớp với trọng số pretrained |

Tham số mặc định nằm trong `PARAMS` của `preprocess.py`. **Giá trị trong yaml được ưu tiên**, tham số nào yaml không ghi thì dùng mặc định.

---

## 4. Cách dùng trong `train.py`

```python
import torch
import torch.nn as nn
import torchvision
from src.common.dataset import load_config, build_loaders

cfg = load_config("configs/base.yaml")        # đọc yaml + áp tham số tiền xử lý
loaders, info = build_loaders(cfg)
device = "cuda" if torch.cuda.is_available() else "cpu"

model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
model.fc = nn.Linear(model.fc.in_features, 1)  # 1 logit, P(tumor) = sigmoid(logit)
model.to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=info["pos_weight"].to(device))

for x, y in loaders["train"]:          # x: [B,3,224,224], y: [B] float 0./1.
    x, y = x.to(device), y.to(device)
    logit = model(x).squeeze(1)
    loss = criterion(logit, y)
    ...
```

**Xử lý lệch lớp** (chọn trong yaml, mục `data.balance`):

- `pos_weight` (mặc định): `pos_weight = số ảnh 0 / số ảnh 1 ≈ 0,12`, truyền vào `BCEWithLogitsLoss`.
- `sampler`: dùng `WeightedRandomSampler`, mỗi batch có tỉ lệ 2 lớp gần 50/50. Khi đó **không** dùng `pos_weight`.

**Lưu ý kỹ thuật:**

- Loader `val` và `test` **không xáo trộn**: dự đoán thứ `i` ứng với `info["datasets"]["test"].df.iloc[i]`.
- Chạy trong Jupyter trên Windows: giữ `num_workers: 0`. Chạy script bằng terminal có thể tăng lên 2–4, với điều kiện code train nằm trong `if __name__ == "__main__":`.
- Sửa `preprocess.py` xong phải **Restart Kernel**. Chỉ `reload` thì `dataset.py` vẫn dùng bản cũ.
- **Chọn ngưỡng trên val.** Tập test chỉ dùng một lần khi chốt mô hình cuối.

---

## 5. Thí nghiệm ablation

Mỗi thí nghiệm là **một file config**: copy `base.yaml` và chỉ đổi `steps` hoặc `mode`. Giữ nguyên model, siêu tham số train và seed để so sánh công bằng.

| Mã | File config | `steps` | `mode` | So với | Trả lời câu hỏi |
|---|---|---|---|---|---|
| E1 | `e1_resize.yaml` | `[]` | gray3 | – | Mốc: chỉ pad vuông + resize |
| E2 | `e2_crop.yaml` | `[crop]` | gray3 | E1 | Crop có giúp không? |
| E3 | `e3_crop_nlm.yaml` | `[crop, denoise]` | gray3 | E2 | NLM có giúp thêm không? |
| E4 | `e4_crop_clahe.yaml` | `[crop, clahe]` | gray3 | E2 | CLAHE có giúp thêm không? |
| E5 | `base.yaml` | `[crop, denoise, clahe]` | gray3 | E3, E4 | Pipeline đầy đủ |
| E6 | `e6_multi.yaml` | `[crop, denoise, clahe]` | multi | E5 | Đầu vào 3 kênh [gốc, CLAHE, khử nhiễu] |

- Mỗi thí nghiệm chạy **3 seed** (ví dụ 42, 43, 44), báo cáo trung bình ± độ lệch chuẩn.
- **Ưu tiên nếu thiếu thời gian:** E1 → E2 → E5, sau đó đến E3, E4, E6.
- Mỗi lần chạy, log lại: tên config, seed, commit hash và các độ đo trên val.

---

## 6. Phối hợp: những điểm Trâm cần xuất ra cho Trang

### 6.1 `models/<tên>/config.json`

Ngoài các trường đã thống nhất, cần **thêm `mode` và `preprocess_params`** để web xử lý ảnh y hệt lúc train:

```json
{
  "arch": "resnet18",
  "img_size": 224,
  "steps": ["crop", "denoise", "clahe"],
  "mode": "gray3",
  "preprocess_params": {"nlm_h": 5, "clahe_clip": 2.0, "clahe_tile": 8, "crop_margin": 0.05},
  "mean": [0.485, 0.456, 0.406],
  "std": [0.229, 0.224, 0.225],
  "class_names": ["no_tumor", "tumor"],
  "threshold": 0.5,
  "gradcam_layer": "layer4",
  "version": "e5_seed42_<commit>",
  "metrics": {"val_auc": 0.0, "val_recall": 0.0, "val_specificity": 0.0}
}
```

Phía web (Trang) sẽ dùng như sau:

```python
from src.common.preprocess import preprocess, intermediates, update_params

update_params(cfg["preprocess_params"])
x = preprocess(img, steps=tuple(cfg["steps"]), size=cfg["img_size"],
               train=False, mode=cfg["mode"])
```

### 6.2 `predict()` và `explain()`

- `predict()` nhận ảnh dạng PIL hoặc numpy (web upload) và tự gọi `preprocess(..., train=False)`.
- `explain()` trả `cam` kích thước **224×224, khớp với ảnh sau tiền xử lý**, không khớp với ảnh gốc, vì ảnh đã bị crop và pad. Ảnh nền để chồng heatmap lên lấy từ `intermediates(img, steps, size)["clahe"]`. Key `"clahe"` luôn chứa ảnh cuối cùng trước chuẩn hoá, kể cả khi tắt CLAHE.

### 6.3 File dự đoán cho phân tích lỗi

Sau khi chạy đánh giá, xuất `reports/tables/preds_<thí_nghiệm>_seed<seed>.csv` với các cột:

```
filepath, label4, label_bin, split, prob, pred, threshold
```

Lấy `filepath` và `label4` từ `info["datasets"]["test"].df` theo đúng thứ tự loader. Trang dùng file này cho `error_analysis.py`: confusion matrix, ca dương tính giả và âm tính giả, loại u hay bị bỏ sót, Grad-CAM các ca sai.

### 6.4 Bảng kết quả

Lưu `reports/tables/ablation.csv`: mỗi dòng là một thí nghiệm, gồm Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, PR-AUC (trung bình ± độ lệch qua 3 seed) và thời gian suy luận. Trang sẽ đưa bảng này vào báo cáo cùng baseline HOG/LBP + SVM (E0).

---

## 7. Việc tiếp theo

| Người | Việc | Phụ thuộc |
|---|---|---|
| Trâm | Train ResNet18 với E1, E2, E5 trước, rồi E3, E4, E6; chọn ngưỡng trên val | Đã sẵn sàng |
| Trâm | `model_io.py` (`load_model`, `predict`), `gradcam.py` (`explain`), `config.json` theo mục 6.1 | – |
| Trang | `hog_svm.py`: baseline E0 dùng cùng `splits.csv` và `preprocess.py` | Đã sẵn sàng |
| Trang | `app.py`: dựng khung web với dữ liệu giả, lắp hàm thật khi Trâm có model | Mục 6.1, 6.2 |
| Trang | `error_analysis.py` + báo cáo | Mục 6.3, 6.4 |
| Cả hai | Hỗ trợ chạy ablation nếu cần thêm máy (Colab) | – |

**Quy ước chung:** `seed = 42`; mỗi thí nghiệm một file config; mỗi lần chạy log kèm commit hash; tập test chỉ dùng khi chốt mô hình cuối; mỗi người làm trên nhánh riêng, PR do người kia duyệt. Có thắc mắc về dữ liệu hay tiền xử lý thì hỏi Trang trước khi tự sửa `preprocess.py`, vì mọi thay đổi ở file này đều ảnh hưởng đến kết quả của tất cả thí nghiệm.