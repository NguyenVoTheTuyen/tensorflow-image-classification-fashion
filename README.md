## Image Classification - Fashion MNIST (TensorFlow/Keras)

### Tổng quan

Ứng dụng huấn luyện mô hình CNN phân loại 10 lớp của Fashion-MNIST, hỗ trợ:

- **Train**: huấn luyện và lưu model
- **Eval**: đánh giá trên tập test
- **Predict**: dự đoán cho 1 ảnh bất kỳ qua CLI

### Yêu cầu

- Python 3.11 (khuyến nghị)
- Thư viện trong `requirements.txt`

### Cài đặt

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Sử dụng

- Train + evaluate + lưu model:

```bash
python main.py --mode train --epochs 5 --batch-size 64
```

- Chỉ evaluate model đã lưu:

```bash
python main.py --mode eval
```

- Dự đoán 1 ảnh (ảnh bất kỳ, sẽ tự chuyển grayscale 28x28 và chuẩn hóa):

```bash
python main.py --mode predict --image /absolute/path/to/image.jpg
```

- Chạy API FastAPI (mặc định):

```bash
python main.py
# hoặc tùy chọn host/port/reload
python main.py --mode serve --host 0.0.0.0 --port 8000 --reload
```

- Gọi thử dự đoán bằng cURL:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/absolute/path/to/image_28x28.png"
```

- Dùng giao diện HTML để resize và gọi API tự động:
  - Mở file `resize.html` trong trình duyệt
  - Chọn ảnh bất kỳ, trang sẽ tự resize về 28×28 và gọi `POST /predict`
  - Nếu bạn thay đổi cổng/host của server, sửa hằng `API_BASE` trong `resize.html`

### Đường dẫn model

- Model được lưu tại: `model_fashion_mnist.keras`

### Nhãn lớp (CLASS_NAMES)

```
["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]
```

### Ghi chú

- Ảnh đầu vào càng giống bối cảnh thời trang (quần áo, giày dép) thì kết quả càng hợp lý.
- Tham số mặc định: `epochs=5`, `batch_size=64`, `mode=serve` (chạy API).
- Cần train trước khi serve nếu chưa có file model: `model_fashion_mnist.keras`.
