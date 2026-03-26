"""
HỆ THỐNG NHẬN DIỆN KHUÔN MẶT
Sử dụng dlib cho nhận diện khuôn mặt
Giao diện: Tkinter - Ổn định, không nháy
"""

import cv2
import dlib
import numpy as np
import os
import time
import threading
import pickle
from PIL import Image, ImageDraw, ImageFont, ImageTk
import tkinter as tk
from tkinter import messagebox

WINDOW_W = 1000
WINDOW_H = 700
CAM_W, CAM_H = 640, 480

class FaceRecognitionApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("HỆ THỐNG NHẬN DIỆN KHUÔN MẶT")
        self.root.geometry(f"{WINDOW_W}x{WINDOW_H}")
        self.root.configure(bg='#1a1a2e')
        self.root.resizable(False, False)
        
        self.current_view = 'home'
        self.cap = None
        self.is_streaming = False
        self.collecting = False
        
        self.current_frame = None
        self.frame_lock = threading.Lock()
        self.collected_count = 0
        self.current_user_id = None
        
        self.face_detector = dlib.get_frontal_face_detector()
        self.face_recognizer = None
        self.label_names = {}
        
        self.load_fonts()
        self.load_models()
        self.setup_ui()
    
    def load_fonts(self):
        self.font_title = ("Segoe UI", 28, "bold")
        self.font_subtitle = ("Segoe UI", 18)
        self.font_normal = ("Segoe UI", 14)
        self.font_small = ("Segoe UI", 12)
    
    def load_models(self):
        recognizer_path = "trainer.yml"
        if os.path.exists(recognizer_path):
            self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.face_recognizer.read(recognizer_path)
        
        label_path = "label_names.pkl"
        if os.path.exists(label_path):
            with open(label_path, 'rb') as f:
                self.label_names = pickle.load(f)
    
    def setup_ui(self):
        self.sidebar = tk.Frame(self.root, width=200, bg='#16213e')
        self.sidebar.pack(side="left", fill="y")
        
        tk.Label(
            self.sidebar, 
            text="👤 FACE ID",
            font=("Segoe UI", 24, "bold"),
            bg='#16213e',
            fg='#00d4ff'
        ).pack(pady=30)
        
        buttons = [
            ("🏠 Trang chủ", "home"),
            ("📷 Thu thập", "collect"),
            ("⚙️ Huấn luyện", "train"),
            ("🎯 Nhận diện", "recognize"),
        ]
        
        self.nav_buttons = []
        for text, view in buttons:
            btn = tk.Button(
                self.sidebar,
                text=text,
                command=lambda v=view: self.show_view(v),
                width=18,
                height=2,
                bg='#1a1a2e',
                fg='#fff',
                font=self.font_small,
                relief='flat',
                bd=0,
                activebackground='#2d2d4a',
                activeforeground='#00d4ff'
            )
            btn.pack(pady=8, padx=10)
            self.nav_buttons.append(btn)
        
        self.main_frame = tk.Frame(self.root, bg='#0a0a14')
        self.main_frame.pack(side="right", fill="both", expand=True)
        
        self.show_view("home")
    
    def show_view(self, view):
        self.current_view = view
        
        for widget in self.main_frame.winfo_children():
            widget.destroy()
        
        if view == "home":
            self.home_view()
        elif view == "collect":
            self.collect_view()
        elif view == "train":
            self.train_view()
        elif view == "recognize":
            self.recognize_view()
        
        if view in ['collect', 'recognize']:
            self.start_camera()
        else:
            self.stop_camera()
    
    def home_view(self):
        tk.Label(
            self.main_frame,
            text="CHÀO MỪNG ĐẾN HỆ THỐNG",
            font=self.font_title,
            bg='#0a0a14',
            fg='#00d4ff'
        ).pack(pady=50)
        
        tk.Label(
            self.main_frame,
            text="NHẬN DIỆN KHUÔN MẶT",
            font=self.font_subtitle,
            bg='#0a0a14',
            fg='#888'
        ).pack()
        
        info_frame = tk.Frame(self.main_frame, bg='#1a1a2e', relief='raised', bd=0)
        info_frame.pack(pady=40, padx=50)
        
        features = [
            ("📷", "Thu thập khuôn mặt", "Chụp ảnh và lưu\ndữ liệu khuôn mặt"),
            ("⚙️", "Huấn luyện mô hình", "Train model nhận\ndiện từ dữ liệu"),
            ("🎯", "Nhận diện khuôn mặt", "Đưa vào camera\nđể nhận diện"),
        ]
        
        for i, (icon, title_text, desc) in enumerate(features):
            feature_frame = tk.Frame(info_frame, bg='#16213e', relief='raised', bd=0)
            feature_frame.grid(row=0, column=i, padx=15, pady=20)
            
            tk.Label(feature_frame, text=icon, font=("Segoe UI", 40), bg='#16213e').pack(pady=15)
            tk.Label(feature_frame, text=title_text, font=("Segoe UI", 14, "bold"), bg='#16213e', fg='#fff').pack()
            tk.Label(feature_frame, text=desc, font=self.font_small, bg='#16213e', fg='#888', justify='center').pack(pady=(0, 15))
        
        user_count = 0
        if os.path.exists("dataset"):
            user_count = len([d for d in os.listdir("dataset") if os.path.isdir(f"dataset/{d}")])
        
        tk.Label(self.main_frame, text=f"Đã thu thập: {user_count} người", font=self.font_normal, bg='#0a0a14', fg='#4ecca3').pack(pady=10)
    
    def collect_view(self):
        tk.Label(
            self.main_frame,
            text="📷 THU THẬP KHUÔN MẶT",
            font=self.font_title,
            bg='#0a0a14',
            fg='#00d4ff'
        ).pack(pady=20)
        
        camera_frame = tk.Frame(self.main_frame, bg='#1a1a2e', relief='raised', bd=2)
        camera_frame.pack(pady=20, padx=50)
        
        self.camera_label = tk.Label(camera_frame, text="", width=CAM_W//2, height=CAM_H//2+20, bg='#000', anchor='center')
        self.camera_label.pack(pady=5)
        
        control_frame = tk.Frame(self.main_frame, bg='#0a0a14')
        control_frame.pack(pady=10)
        
        tk.Label(control_frame, text="ID người:", font=self.font_normal, bg='#0a0a14', fg='#fff').pack(side="left", padx=10)
        
        self.user_id_entry = tk.Entry(control_frame, width=15, font=self.font_normal, bg='#1a1a2e', fg='#fff', insertbackground='#fff')
        self.user_id_entry.pack(side="left", padx=10)
        
        self.start_collect_btn = self.create_button(control_frame, "▶ BẮT ĐẦU", "#27ae60", self.start_collection)
        self.stop_collect_btn = self.create_button(control_frame, "⏹ DỪNG", "#e74c3c", self.stop_collection, state='disabled')
        
        self.collect_status = tk.Label(
            self.main_frame,
            text="",
            font=self.font_normal,
            bg='#0a0a14',
            fg='#4ecca3'
        )
        self.collect_status.pack(pady=5)
    
    def train_view(self):
        tk.Label(
            self.main_frame,
            text="⚙️ HUẤN LUYỆN MÔ HÌNH",
            font=self.font_title,
            bg='#0a0a14',
            fg='#00d4ff'
        ).pack(pady=30)
        
        info_frame = tk.Frame(self.main_frame, bg='#1a1a2e', relief='raised', bd=0)
        info_frame.pack(pady=20, padx=50)
        
        users = []
        total_samples = 0
        if os.path.exists("dataset"):
            for user_id in sorted(os.listdir("dataset")):
                user_path = f"dataset/{user_id}"
                if os.path.isdir(user_path):
                    count = len([f for f in os.listdir(user_path) if f.endswith('.jpg')])
                    users.append((user_id, count))
                    total_samples += count
        
        tk.Label(info_frame, text=f"📊 Tổng số người: {len(users)}", font=self.font_normal, bg='#1a1a2e', fg='#fff').pack(pady=10)
        tk.Label(info_frame, text=f"📷 Tổng mẫu ảnh: {total_samples}", font=self.font_normal, bg='#1a1a2e', fg='#fff').pack(pady=10)
        
        for user_id, count in users:
            tk.Label(info_frame, text=f"  👤 ID {user_id}: {count} ảnh", font=self.font_small, bg='#1a1a2e', fg='#888').pack()
        
        self.train_btn = self.create_button(self.main_frame, "🚀 BẮT ĐẦU HUẤN LUYỆN", "#9b59b6", self.train_model, width=25)
        
        self.train_status = tk.Label(self.main_frame, text="", font=self.font_normal, bg='#0a0a14', fg='#f39c12')
        self.train_status.pack(pady=10)
    
    def recognize_view(self):
        tk.Label(
            self.main_frame,
            text="🎯 NHẬN DIỆN KHUÔN MẶT",
            font=self.font_title,
            bg='#0a0a14',
            fg='#00d4ff'
        ).pack(pady=20)
        
        camera_frame = tk.Frame(self.main_frame, bg='#1a1a2e', relief='raised', bd=2)
        camera_frame.pack(pady=20, padx=50)
        
        self.recognize_label = tk.Label(camera_frame, text="", width=CAM_W//2, height=CAM_H//2+20, bg='#000', anchor='center')
        self.recognize_label.pack(pady=5)
        
        self.recognize_status = tk.Label(
            self.main_frame,
            text="",
            font=self.font_normal,
            bg='#0a0a14',
            fg='#4ecca3'
        )
        self.recognize_status.pack(pady=10)
        
        btn_frame = tk.Frame(self.main_frame, bg='#0a0a14')
        btn_frame.pack(pady=10)
        
        self.start_recognize_btn = self.create_button(btn_frame, "▶ BẮT ĐẦU NHẬN DIỆN", "#3498db", self.start_recognition)
        self.stop_recognize_btn = self.create_button(btn_frame, "⏹ DỪNG", "#e74c3c", self.stop_recognition, state='disabled')
    
    def create_button(self, parent, text, color, command, width=15, state='normal'):
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            width=width,
            height=2,
            bg=color,
            fg='#fff',
            font=self.font_small,
            relief='flat',
            bd=0,
            state=state,
            activebackground=self.darken_color(color),
            activeforeground='#fff'
        )
        btn.pack(side="left", padx=10)
        return btn
    
    def darken_color(self, hex_color):
        r = int(hex_color[1:3], 16)
        g = int(hex_color[3:5], 16)
        b = int(hex_color[5:7], 16)
        r, g, b = max(0, r-30), max(0, g-30), max(0, b-30)
        return f'#{r:02x}{g:02x}{b:02x}'
    
    def start_camera(self):
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)
        if not self.is_streaming:
            self.is_streaming = True
            self.stream_thread = threading.Thread(target=self.camera_loop, daemon=True)
            self.stream_thread.start()
        self.update_camera_label()
    
    def stop_camera(self):
        self.is_streaming = False
    
    def camera_loop(self):
        while self.is_streaming:
            ret, frame = self.cap.read()
            if ret:
                with self.frame_lock:
                    self.current_frame = frame.copy()
            time.sleep(0.03)
    
    def update_camera_label(self):
        if not self.is_streaming or self.current_view not in ['collect', 'recognize']:
            return
        
        frame = None
        with self.frame_lock:
            if self.current_frame is not None:
                frame = self.current_frame.copy()
        
        if frame is not None:
            frame = self.process_frame(frame)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img = img.resize((CAM_W, CAM_H), Image.Resampling.LANCZOS)
            self.photoimage = ImageTk.PhotoImage(image=img)
            
            if self.current_view == 'collect':
                self.camera_label.configure(image=self.photoimage)
            elif self.current_view == 'recognize':
                self.recognize_label.configure(image=self.photoimage)
        
        self.root.after(33, self.update_camera_label)
    
    def process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector(gray, 0)
        
        for face in faces:
            x, y, w, h = face.left(), face.top(), face.width(), face.height()
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            if self.current_view == 'collect' and self.collecting:
                cv2.putText(frame, "DANG THU THAP...", (x, y-10),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"Da chup: {self.collected_count}", (10, 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            if self.current_view == 'recognize' and self.face_recognizer:
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (150, 150))
                
                label, confidence = self.face_recognizer.predict(face_img)
                user_id = self.label_names.get(label, "Unknown")
                
                color = (0, 255, 0) if confidence < 70 else (0, 165, 255)
                text = f"{user_id} ({confidence:.0f}%)"
                
                cv2.putText(frame, text, (x, y-10),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                self.recognize_status.configure(text=f"👤 Phát hiện: {user_id}")
        
        return frame
    
    def start_collection(self):
        user_id = self.user_id_entry.get().strip()
        if not user_id:
            messagebox.showwarning("Cảnh báo", "Vui lòng nhập ID người dùng!")
            return
        
        user_path = f"dataset/{user_id}"
        if not os.path.exists(user_path):
            os.makedirs(user_path)
        
        self.collecting = True
        self.collected_count = 0
        self.current_user_id = user_id
        self.collect_interval = 15
        self.frame_count = 0
        
        self.start_collect_btn.configure(state='disabled', bg=self.darken_color('#27ae60'))
        self.stop_collect_btn.configure(state='normal', bg='#e74c3c')
        self.collect_status.configure(text=f"Đang thu thập cho: {user_id}")
        
        self.collection_loop()
    
    def collection_loop(self):
        if not self.collecting or self.current_view != 'collect':
            return
        
        with self.frame_lock:
            if self.current_frame is None:
                self.root.after(30, self.collection_loop)
                return
            frame = self.current_frame.copy()
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector(gray, 0)
        
        self.frame_count += 1
        
        if self.frame_count % self.collect_interval == 0 and len(faces) > 0:
            for face in faces:
                x, y, w, h = face.left(), face.top(), face.width(), face.height()
                
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (150, 150))
                
                timestamp = int(time.time() * 1000)
                filename = f"dataset/{self.current_user_id}/face_{timestamp}.jpg"
                cv2.imwrite(filename, face_img)
                
                self.collected_count += 1
                self.collect_status.configure(text=f"Đã thu thập: {self.collected_count} ảnh")
                break
        
        self.root.after(30, self.collection_loop)
    
    def stop_collection(self):
        self.collecting = False
        self.start_collect_btn.configure(state='normal', bg='#27ae60')
        self.stop_collect_btn.configure(state='disabled', bg=self.darken_color('#e74c3c'))
        self.collect_status.configure(text=f"Hoàn thành! Đã thu thập {self.collected_count} ảnh cho {self.current_user_id}")
    
    def train_model(self):
        if not os.path.exists("dataset"):
            messagebox.showwarning("Cảnh báo", "Không có dữ liệu để huấn luyện!")
            return
        
        self.train_status.configure(text="⏳ Đang huấn luyện...")
        self.train_btn.configure(state='disabled', bg=self.darken_color('#9b59b6'))
        
        threading.Thread(target=self._train_model_thread, daemon=True).start()
    
    def _train_model_thread(self):
        faces = []
        labels = []
        label_names = {}
        label_id = 0
        
        for user_id in sorted(os.listdir("dataset")):
            user_path = f"dataset/{user_id}"
            if not os.path.isdir(user_path):
                continue
            
            label_names[label_id] = user_id
            
            for img_file in os.listdir(user_path):
                if not img_file.endswith('.jpg'):
                    continue
                
                img_path = f"{user_path}/{img_file}"
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                
                if img is not None:
                    faces.append(img)
                    labels.append(label_id)
            
            label_id += 1
        
        if len(faces) == 0:
            self.train_status.configure(text="❌ Không tìm thấy ảnh nào!")
            self.train_btn.configure(state='normal', bg='#9b59b6')
            return
        
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.train(faces, np.array(labels))
        recognizer.write("trainer.yml")
        
        with open("label_names.pkl", 'wb') as f:
            pickle.dump(label_names, f)
        
        self.face_recognizer = recognizer
        self.label_names = label_names
        
        self.train_status.configure(text=f"✅ Hoàn thành! Đã train {len(faces)} ảnh, {len(label_names)} người")
        self.train_btn.configure(state='normal', bg='#9b59b6')
    
    def start_recognition(self):
        if self.face_recognizer is None:
            messagebox.showwarning("Cảnh báo", "Chưa có mô hình! Vui lòng huấn luyện trước.")
            return
        
        self.is_recognizing = True
        self.start_recognize_btn.configure(state='disabled', bg=self.darken_color('#3498db'))
        self.stop_recognize_btn.configure(state='normal', bg='#e74c3c')
        
        self.recognize_loop()
    
    def recognize_loop(self):
        if not self.is_recognizing or self.current_view != 'recognize':
            return
        
        with self.frame_lock:
            if self.current_frame is not None:
                frame = self.current_frame.copy()
        
        if frame is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_detector(gray, 0)
            
            recognized = []
            for face in faces:
                x, y, w, h = face.left(), face.top(), face.width(), face.height()
                
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (150, 150))
                
                label, confidence = self.face_recognizer.predict(face_img)
                user_id = self.label_names.get(label, "Unknown")
                
                color = (0, 255, 0) if confidence < 70 else (0, 165, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"{user_id} ({confidence:.0f}%)", (x, y-10),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                recognized.append(user_id)
            
            if recognized:
                self.recognize_status.configure(text=f"👤 Phát hiện: {', '.join(set(recognized))}")
            else:
                self.recognize_status.configure(text="Đang quét...")
        
        self.root.after(30, self.recognize_loop)
    
    def stop_recognition(self):
        self.is_recognizing = False
        self.start_recognize_btn.configure(state='normal', bg='#3498db')
        self.stop_recognize_btn.configure(state='disabled', bg=self.darken_color('#e74c3c'))
        self.recognize_status.configure(text="Đã dừng nhận diện")
    
    def on_closing(self):
        self.is_streaming = False
        self.collecting = False
        self.is_recognizing = False
        if self.cap:
            self.cap.release()
        self.root.destroy()
    
    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()

if __name__ == "__main__":
    app = FaceRecognitionApp()
    app.run()
