# HỆ THỐNG NHẬN DIỆN KHUÔN MẶT
## Face Recognition System using Dlib

---

## 📖 GIỚI THIỆU

### Tổng quan
Đây là phần mềm **nhận diện khuôn mặt tự động** sử dụng thư viện **Dlib** kết hợp với **OpenCV**. Hệ thống cho phép thu thập khuôn mặt, huấn luyện mô hình và nhận diện real-time từ camera.

### Ứng dụng
- Kiểm soát ra vào bằng khuôn mặt
- Điểm danh tự động
- Hệ thống thanh toán bằng khuôn mặt
- Bảo mật thiết bị

### Công nghệ sử dụng
| Thư viện | Mục đích |
|----------|----------|
| **Dlib** | Phát hiện và nhận diện khuôn mặt |
| **OpenCV** | Xử lý ảnh, webcam |
| **Python** | Ngôn ngữ lập trình |
| **Tkinter** | Giao diện đồ họa |

---

## 🧠 THUẬT TOÁN

### 1. Phát hiện khuôn mặt (Face Detection)

#### Dlib HOG + SVM
Hệ thống sử dụng **Histogram of Oriented Gradients (HOG)** kết hợp với **Support Vector Machine (SVM)** để phát hiện khuôn mặt.

**Nguyên lý:**
```
1. Chuyển ảnh sang grayscale
2. Tính gradient (hướng thay đổi cường độ sáng)
3. Chia ảnh thành ô (cells) và khối (blocks)
4. Tính histogram cho mỗi ô
5. Chuẩn hóa histogram
6. SVM phân loại: có mặt / không có mặt
```

**Ưu điểm:**
- Nhanh, chính xác cao
- Không cần GPU
- Hoạt động tốt với khuôn mặt thẳng

### 2. Trích xuất đặc trưng (Feature Extraction)

#### 68 Landmarks Detection
Dlib sử dụng **shape_predictor** để tìm 68 điểm landmark trên khuôn mặt:

```
    ┌─────────────────────────────┐
    │     68 LANDMARKS MAP        │
    │                             │
    │   ● 1-17: Jaw line         │
    │   ●18-22: Left eyebrow      │
    │   ●23-26: Right eyebrow     │
    │   ●27-30: Nose bridge       │
    │   ●31-36: Nose bottom       │
    │   ●37-42: Left eye          │
    │   ●43-48: Right eye         │
    │   ●49-60: Outer lips        │
    │   ●61-68: Inner lips        │
    │                             │
    │   (Mắt phải) (Mắt trái)    │
    │      ● ●      ● ●           │
    │                             │
    └─────────────────────────────┘
```

### 3. Nhận diện khuôn mặt (Face Recognition)

#### LBPH (Local Binary Patterns Histogram)
Hệ thống sử dụng thuật toán **LBPH** của OpenCV để nhận diện:

**Các bước:**
```
1. CHIA ẢNH THÀNH Ô (Grid)
   ┌───┬───┬───┐
   │   │   │   │
   ├───┼───┼───┤
   │   │ ● │   │  ← Mỗi ô 3x3 pixels
   ├───┼───┼───┤
   │   │   │   │
   └───┴───┴───┘

2. SO SÁNH VỚI TÂM
   - Pixel trung tâm = 128
   - Láng giềng > 128 → 1
   - Láng giềng < 128 → 0
   
   Ví dụ: [73, 35, 43, 128, 89, 67, 150, 200, 110]
               ↓
   Binary:     [0,  0,  0,  ??,  0,  0,  1,   1,  0]
   
   → Binary: 000001100 = 12

3. TẠO HISTOGRAM
   Đếm số lần xuất hiện của mỗi giá trị (0-255)
   
4. SO SÁNH HISTOGRAM
   - Khoảng cách L1 hoặc L2
   - Người có histogram gần nhất = kết quả
```

**Ưu điểm LBPH:**
- Đơn giản, nhanh
- Không cần nhiều ảnh training
- Độ chính xác khá tốt
- Không bị ảnh hưởng bởi ánh sáng thay đổi

### 4. Mô hình huấn luyện

**Pipeline huấn luyện:**
```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Dataset     │ →  │  Face        │ →  │  LBPH        │
│  Ảnh mặt     │    │  Detection   │    │  Training    │
└──────────────┘    └──────────────┘    └──────────────┘
                                              ↓
                   ┌──────────────┐    ┌──────────────┐
                   │  trainer.yml │ ←  │  Save Model  │
                   │  (Model)     │    │              │
                   └──────────────┘    └──────────────┘
```

---

## 🔧 CÁC KIỂU NHẬN DIỆN KHUÔN MẶT

### So sánh các phương pháp:

| Phương pháp | Độ chính xác | Tốc độ | Yêu cầu GPU | Độ khó |
|-------------|--------------|--------|-------------|--------|
| **LBPH** | 85-90% | Nhanh | Không | Dễ |
| **Dlib 128D** | 99%+ | Trung bình | Không | Trung bình |
| **FaceNet** | 99.65% | Chậm | Có | Khó |
| **ArcFace** | 99.8%+ | Chậm | Có | Khó |
| **DeepFace** | 99%+ | Chậm | Có | Trung bình |

### 1. LBPH (Local Binary Patterns Histogram) - ĐANG DÙNG
- **Độ chính xác:** 85-90%
- **Tốc độ:** Rất nhanh
- **GPU:** Không cần
- **Bộ nhớ:** Thấp
- **Phù hợp:** Ứng dụng đơn giản, < 100 người

### 2. Dlib 128-D Face Embedding
- **Độ chính xác:** 99%+
- **Tốc độ:** Trung bình
- **GPU:** Không cần
- **Cần:** ResNet model (~100MB)

```python
# Ví dụ sử dụng Dlib embedding
face_encoder = dlib.face_recognition_model_v1("dlib_face_recognition_resnet_model_v1.dat")
descriptor = face_encoder.compute_face_descriptor(face_image, shape)
# → Mỗi khuôn mặt = vector 128 chiều
```

### 3. FaceNet (Deep Learning)
- **Độ chính xác:** 99.65%
- **Tốc độ:** Chậm
- **GPU:** Khuyến nghích
- **Output:** Vector 128/512 chiều

### 4. ArcFace (State-of-the-art)
- **Độ chính xác:** 99.8%+
- **Tốc độ:** Chậm
- **GPU:** Bắt buộc
- **Sử dụng:** Hệ thống lớn, production

---

## 📊 ĐỘ CHÍNH XÁC & HIỆU SUẤT

### Độ chính xác ước tính:
```
┌─────────────────────────────────────────────────┐
│  Độ chính xác theo số lượng ảnh training:     │
│                                                 │
│  10  ảnh    →  60-70%                         │
│  30  ảnh    →  75-85%                         │
│  50  ảnh    →  85-90%                         │
│  100 ảnh    →  90-95%                         │
│  200+ ảnh  →  95%+                            │
│                                                 │
│  → Khuyến nghị: 50-100 ảnh/người              │
└─────────────────────────────────────────────────┘
```

### Yếu tố ảnh hưởng đến độ chính xác:
1. **Ánh sáng** - Quan trọng nhất
2. **Số lượng ảnh training**
3. **Góc chụp đa dạng**
4. **Biểu cảm khuôn mặt**
5. **Khoảng cách đến camera**

---

## 📁 CẤU TRÚC MÃ NGUỒN

```
Face_recognition/
├── main.py
│   ├── FaceRecognitionApp
│   │   ├── load_models()       # Load dlib & LBPH model
│   │   ├── setup_ui()          # Tạo giao diện
│   │   ├── home_view()         # Trang chủ
│   │   ├── collect_view()      # Thu thập khuôn mặt
│   │   ├── train_view()        # Huấn luyện
│   │   ├── recognize_view()    # Nhận diện
│   │   ├── camera_loop()       # Luồng camera
│   │   ├── process_frame()     # Xử lý frame
│   │   ├── collect_faces()     # Thu thập ảnh
│   │   └── train_model()       # Train LBPH
│
├── download_model.py           # Tải shape_predictor_68
│
├── dataset/                    # Dữ liệu training
│   ├── 1/
│   │   ├── face_123456.jpg
│   │   ├── face_123457.jpg
│   │   └── ...
│   ├── 2/
│   └── ...
│
├── trainer.yml                 # Model LBPH đã train
├── label_names.pkl             # Mapping: ID → Tên
└── shape_predictor_68_face_landmarks.dat  # Dlib model
```

---

## 🚀 HƯỚNG DẪN CÀI ĐẶT

### Cách 1: Conda (Khuyến nghị - Không lỗi)

```bash
conda create -n face_recognition python=3.9 -y
conda activate face_recognition
conda install -c conda-forge dlib -y
conda install -c conda-forge opencv -y
pip install pillow
python download_model.py
python main.py
```

### Cách 2: Pip (Có thể lỗi)

```bash
conda create -n face_recognition python=3.9 -y
conda activate face_recognition
conda install -c conda-forge cmake -y
pip install dlib opencv-python pillow
python download_model.py
python main.py
```

---

## 📖 CÁCH SỬ DỤNG

### Bước 1: Thu thập khuôn mặt
1. Chọn tab **📷 Thu thập**
2. Nhập ID người dùng (VD: 1, 2, 3...)
3. Nhấn **▶ BẮT ĐẦU**
4. Di chuyển khuôn mặt trước camera
5. Nhấn **⏹ DỪNG** khi đã đủ ảnh

### Bước 2: Huấn luyện
1. Chọn tab **⚙️ Huấn luyện**
2. Xem số lượng người và ảnh
3. Nhấn **🚀 BẮT ĐẦU HUẤN LUYỆN**
4. Đợi hoàn thành (~1-5 phút)

### Bước 3: Nhận diện
1. Chọn tab **🎯 Nhận diện**
2. Nhấn **▶ BẮT ĐẦU NHẬN DIỆN**
3. Hệ thống tự động nhận diện

---

## ⚠️ LƯU Ý

- Thu thập **50-100 ảnh** cho mỗi người
- Đảm bảo **ánh sáng tốt**
- Di chuyển khuôn mặt để đa dạng góc
- Model dlib ~100MB cần tải trước

---

## 📝 LICENSE

MIT License - Sử dụng tự do cho mục đích học tập và nghiên cứu.
