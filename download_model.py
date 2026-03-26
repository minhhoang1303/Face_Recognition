"""
Tải model dlib cho nhận diện khuôn mặt
Chạy script này TRƯỚC KHI chạy main.py
"""

import urllib.request
import os
import sys

MODELS = {
    "shape_predictor_68_face_landmarks.dat": 
        "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
}

def download_file(url, filename):
    if os.path.exists(filename):
        print(f"✓ {filename} đã tồn tại")
        return True
    
    print(f"Đang tải {filename}...")
    print(f"URL: {url}")
    
    try:
        urllib.request.urlretrieve(url, filename + ".bz2")
        print(f"Tải xong! Đang giải nén...")
        
        import bz2
        with bz2.open(filename + ".bz2", 'rb') as f_in:
            with open(filename, 'wb') as f_out:
                f_out.write(f_in.read())
        
        os.remove(filename + ".bz2")
        print(f"✓ {filename} đã sẵn sàng!")
        return True
    except Exception as e:
        print(f"Lỗi khi tải: {e}")
        
        if os.path.exists(filename + ".bz2"):
            os.remove(filename + ".bz2")
        
        print("\n⚠ Nếu tải thất bại, bạn có thể tải thủ công:")
        print(f"1. Truy cập: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
        print(f"2. Giải nén file .bz2")
        print(f"3. Đặt file 'shape_predictor_68_face_landmarks.dat' vào thư mục hiện tại")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("TẢI MODEL DLIB CHO NHẬN DIỆN KHUÔN MẶT")
    print("=" * 50)
    print()
    
    success = True
    for filename, url in MODELS.items():
        if not download_file(url, filename):
            success = False
    
    print()
    if success:
        print("✓ Hoàn thành! Chạy main.py để bắt đầu.")
    else:
        print("⚠ Một số model chưa tải được. Bạn vẫn có thể chạy main.py nhưng cần tải model thủ công.")
