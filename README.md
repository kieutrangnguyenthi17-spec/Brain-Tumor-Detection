# Phát hiện khối u não trên ảnh MRI: Tiền xử lý, EDA và Baseline

Bài toán phân loại nhị phân: `0 = no_tumor`, `1 = tumor`.

## 1. Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `src/preprocess.py` | Tiền xử lý, chia tập, augmentation |
| `notebooks/eda_preprocessing.ipynb` | Phân tích dữ liệu (EDA) |
| `src/train_hogsvm.py` | Baseline HOG + Linear SVM |
| `results/HOGSVM/<case>/` | Kết quả của từng case |

## 2. Cài đặt (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install tensorflow "numpy<2.6" "opencv-python<5" pandas scikit-learn matplotlib tqdm joblib streamlit
```

OpenCV phải là bản 4.x vì baseline dùng `cv2.HOGDescriptor`.

## 3. Dữ liệu

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle). Giải nén vào `data/raw/` sao cho có `Training/` và `Testing/`.

Bốn lớp gốc được gộp thành hai: `glioma`, `meningioma`, `pituitary` là `tumor`; `notumor` là `no_tumor`.

| Tập | no_tumor | tumor | Tổng |
|---|---|---|---|
| Train (sau augmentation) | 10.000 | 12.932 | 22.932 |
| Validation | 250 | 809 | 1.059 |
| Test | 400 | 1.178 | 1.578 |

Ảnh giống hệt nhau sau tiền xử lý (MD5 trên pixel) được loại trước khi chia train/validation: 22 ảnh trùng trong test, 116 ảnh train trùng với test, 192 ảnh trùng trong train.

## 4. Tiền xử lý

1. Chuyển xám, Gaussian blur 5×5.
2. Threshold (ngưỡng 45), erode và dilate.
3. Tìm contour vùng não và crop, có chừa lề. Nếu contour quá nhỏ thì giữ ảnh gốc.
4. CLAHE trên kênh L (tùy chọn, mặc định tắt).
5. Resize 224×224.

Giá trị pixel được chuẩn hóa về [0, 1] khi train mô hình mạng nơ-ron.

- **Chia tập:** validation lấy 20% từ `Training/`; `Testing/` giữ riêng làm test. Seed 42.
- **Augmentation (chỉ trên train):** xoay tối đa ±10°, co giãn, lật ngang, đổi độ sáng và tương phản. Mỗi ảnh `tumor` thành 4 ảnh, mỗi ảnh `no_tumor` thành 10 ảnh (tính cả ảnh gốc).

```powershell
python src/preprocess.py
```

## 5. Baseline: HOG + Linear SVM

Ảnh xám 128×128, HOG (9 hướng, ô 16×16, khối 2×2, 1.764 đặc trưng), chuẩn hóa bằng `StandardScaler`, phân loại bằng `LinearSVC`. `C` được chọn theo F1 trên tập validation trong {0.01, 0.1, 1, 10}. Xác suất được hiệu chuẩn bằng sigmoid (3-fold).

```powershell
python src/train_hogsvm.py
```

## 6. So sánh kỹ thuật tiền xử lý

| Case | Crop | Augmentation | CLAHE |
|---|---|---|---|
| `nocrop_noaug` | Không | Không | Không |
| `crop_noaug` | Có | Không | Không |
| `crop_aug` | Có | Có | Không |
| `crop_aug_clahe` | Có | Có | Có |

Tạo dữ liệu (`crop_aug` dùng `data/processed`):

```powershell
python src/preprocess.py --no-crop --tumor-copies 1 --no-tumor-copies 1 --output data/nocrop_noaug --stats data/nocrop_noaug/stats.json --figures data/nocrop_noaug/figures
python src/preprocess.py --tumor-copies 1 --no-tumor-copies 1 --output data/crop_noaug --stats data/crop_noaug/stats.json --figures data/crop_noaug/figures
python src/preprocess.py --clahe --output data/crop_aug_clahe --stats data/crop_aug_clahe/stats.json --figures data/crop_aug_clahe/figures
```

Train:

```powershell
foreach ($c in "nocrop_noaug","crop_noaug","crop_aug_clahe") {
  python src/train_hogsvm.py --data-dir data/$c --model-out results/HOGSVM/$c/model.joblib --results-dir results/HOGSVM/$c
}
```

### Kết quả trên tập test (ngưỡng 0,5)

| Case | Accuracy | Precision | Recall | F1 | Specificity | ROC AUC |
|---|---|---|---|---|---|---|
| `nocrop_noaug` | 93,66% | 99,45% | 92,02% | 95,59% | 98,50% | 0,9817 |
| `crop_noaug` | 96,01% | 99,12% | 95,50% | 97,28% | 97,50% | 0,9918 |
| `crop_aug` | 94,17% | 99,45% | 92,70% | 95,96% | 98,50% | 0,9909 |
| `crop_aug_clahe` | 93,66% | 99,36% | 92,11% | 95,59% | 98,25% | 0,9875 |

- **Crop có ích:** accuracy tăng từ 93,66% lên 96,01%, recall tăng từ 92,02% lên 95,50%.
- **Augmentation không giúp HOG + SVM:** recall giảm từ 95,50% xuống 92,70%, specificity tăng nhẹ.
- **CLAHE không giúp thêm:** các chỉ số thấp hơn nhẹ so với `crop_aug`.

## 7. Hạn chế

- Ảnh `notumor` có độ phân giải nhỏ hơn rõ so với các lớp u, mô hình có thể học theo nguồn ảnh.
- Train và validation chia theo ảnh, không theo bệnh nhân; bộ lọc MD5 không phát hiện được ảnh gần giống.
- Resize ép về hình vuông nên ảnh bị kéo giãn nhẹ.