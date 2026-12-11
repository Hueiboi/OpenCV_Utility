# Dùng Python 3.11 bản slim để image nhẹ
FROM python:3.11-slim

# Thư mục làm việc bên trong container
WORKDIR /app

# Cài Tesseract OCR (kèm tiếng Việt) và thư viện đồ hoạ tối thiểu cho OpenCV trên Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-vie \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy riêng requirements.txt trước để tận dụng cache của Docker khi chỉ sửa code .py
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy phần mã nguồn còn lại vào container
COPY . .

# Streamlit mặc định chạy ở cổng 8501
EXPOSE 8501

# Bắt buộc lắng nghe 0.0.0.0 để trình duyệt bên ngoài container truy cập được
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
