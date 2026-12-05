# Brain Tumor Detection (Phát hiện khối u não trên ảnh MRI)

**Đề tài 4 — Môn Xử lý ảnh số**  
Hệ thống nhận dạng ảnh MRI não (Có khối u / Không có khối u) sử dụng mạng nơ-ron tích chập (CNN), kết hợp trực quan hóa vùng nghi ngờ bằng kỹ thuật **Grad-CAM** trên giao diện Web Demo.


## 1. Dữ liệu (Dataset)
- **Nguồn dữ liệu:** Brain Tumor MRI Dataset (Kaggle) — *https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri*
- **Bài toán:** Phân loại nhị phân (Binary Classification) gồm 2 lớp: `No Tumor` (0) và `Tumor` (1).
- **Hướng dẫn thiết lập:** Tải dataset từ link trên, giải nén và đặt vào thư mục `data/raw/` (thư mục này đã được cấu hình trong `.gitignore` để không đẩy dữ liệu nặng lên Git).

## 2. Cấu trúc thư mục dự án

```text
Brain-Tumor-Detection/
├── configs/                # Cấu hình tham số huấn luyện (base, resnet18, effnet_b0)
├── data/
│   ├── raw/                # Chứa dataset MRI gốc (không commit lên Git)
│   └── splits.csv          # Danh sách chia tập train / val / test
├── src/
│   ├── common/             # Tiền xử lý ảnh, nạp dữ liệu và lưu/tải model
│   ├── classical/          # Mô hình truyền thống HOG + SVM (Baseline E0)
│   ├── cls/                # Huấn luyện CNN, dự đoán (infer) và tạo Grad-CAM
│   └── eval/               # Đánh giá chỉ số (Accuracy, F1, Confusion Matrix) & phân tích lỗi
├── app/                    # Mã nguồn giao diện Web Demo (Streamlit)
├── models/                 # Lưu trọng số mô hình tốt nhất (best.pt) và config.json
├── reports/                # Biểu đồ (figures/), bảng kết quả (tables/) và file báo cáo
├── notebooks/              # File Jupyter Notebook khám phá dữ liệu (EDA)
├── tests/                  # Kiểm thử định dạng dữ liệu và đầu ra mô hình
├── requirements.txt        # Danh sách thư viện Python cần thiết
└── README.md               # Tài liệu hướng dẫn dự án