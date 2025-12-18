# Hướng Dẫn Cài Đặt và Chạy Source Code AI FinalTerm

Dự án này bao gồm hai phần chính:
1.  **Ứng dụng Web (Flask)**: Để tạo ảnh phong cách Đông Hồ từ ảnh thật (`run.py`).
2.  **Training Script**: Mã nguồn để huấn luyện model LoRA (`train.py`) - *Lưu ý: Script này được tối ưu cho Google Colab*.

## Yêu Cầu Hệ Thống

*   **Python**: Phiên bản 3.10 trở lên.
*   **GPU (Khuyến nghị)**: NVIDIA GPU với VRAM từ 4GB trở lên để chạy ứng dụng web mượt mà. Nếu không có GPU, ứng dụng sẽ chạy trên CPU nhưng sẽ rất chậm.
*   **RAM**: Tối thiểu 8GB (khuyến nghị 16GB).

## 1. Cài Đặt Môi Trường

### Bước 1: Cài đặt Python
Nếu chưa có Python, hãy tải và cài đặt từ [python.org](https://www.python.org/downloads/).

### Bước 2: Tạo môi trường ảo (Virtual Environment)
Mở Terminal (Command Prompt hoặc PowerShell) tại thư mục chứa source code và chạy lệnh:

```bash
python -m venv venv
```

### Bước 3: Kích hoạt môi trường ảo
*   **Windows**:
    ```bash
    .\venv\Scripts\activate
    ```
*   **macOS/Linux**:
    ```bash
    source venv/bin/activate
    ```

### Bước 4: Cài đặt thư viện
Chạy lệnh sau để cài đặt các thư viện cần thiết từ file `requirements.txt`:

```bash
pip install -r requirements.txt
```

> **Lưu ý**: Nếu bạn gặp lỗi liên quan đến `torch` (PyTorch), hãy truy cập [pytorch.org](https://pytorch.org/get-started/locally/) để lấy lệnh cài đặt phù hợp với cấu hình máy của bạn (CUDA version).

## 2. Chạy Ứng Dụng Web (Generate Ảnh)

File `run.py` khởi chạy một server Flask để bạn có thể tải ảnh lên và chuyển đổi sang phong cách Đông Hồ.

![Giao diện Demo](static/image.png)

### Bước 1: Chuẩn bị Model
Đảm bảo file `pytorch_lora_weights.safetensors` đã nằm trong thư mục gốc của dự án. Đây là file trọng số LoRA đã được huấn luyện.

### Bước 2: Chạy Server
Trong Terminal (đang kích hoạt venv), chạy lệnh:

```bash
python run.py
```

### Bước 3: Sử dụng
1.  Mở trình duyệt web và truy cập: `http://localhost:5000`
2.  Giao diện web sẽ hiện ra.
3.  Chọn ảnh cần chuyển đổi.
4.  Chọn chế độ (Mode):
    *   **Kết hợp (Mix)**: Cân bằng giữa ảnh gốc và phong cách Đông Hồ.
    *   **Full LoRA**: Phong cách Đông Hồ đậm nét.
    *   **SD Only**: Chỉ dùng Stable Diffusion (không dùng LoRA).
5.  Nhấn nút để tạo ảnh. Kết quả sẽ hiển thị trên màn hình và được lưu trong thư mục `static/outputs`.

## 3. Huấn Luyện Model (Training)

File `train.py` chứa mã nguồn để huấn luyện (fine-tune) model LoRA.

**Lưu ý quan trọng**:
*   Script `train.py` hiện tại được viết để chạy trên **Google Colab** (sử dụng `google.colab` để mount Google Drive).
*   Để chạy file này, bạn nên upload nó lên Google Colab và làm theo các hướng dẫn trong file (cấu hình đường dẫn dataset, output...).
*   Nếu muốn chạy training trên máy cá nhân (Local PC), bạn cần:
    1.  Có GPU mạnh (VRAM > 12GB khuyến nghị).
    2.  Sửa lại code để loại bỏ các phần liên quan đến Google Drive.
    3.  Cài đặt môi trường training đầy đủ (accelerate, bitsandbytes, v.v.).

## Cấu Trúc Thư Mục

*   `run.py`: File chính chạy ứng dụng web.
*   `train.py`: Script huấn luyện model.
*   `requirements.txt`: Danh sách thư viện.
*   `static/`: Chứa file tĩnh (CSS, JS, ảnh upload/output).
*   `templates/`: Chứa giao diện HTML (`index.html`).
*   `pytorch_lora_weights.safetensors`: File model LoRA.

## Nguồn Tham Khảo & Tác Giả

*   **Dataset**: [MMLab UIT Dataset](https://mmlab.uit.edu.vn/dataset/2023/09/25/datasets)
*   **GVHD**: TS. Lê Hoàng Hiệp
*   **SVTH**: Nguyễn Hoàng Nhật Tân - MSSV: 22050101

