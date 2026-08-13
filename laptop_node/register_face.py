import cv2
import face_recognition
import json
import os
import numpy as np
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

FACES_FILE = "known_faces.json"

def load_known_faces():
    if os.path.exists(FACES_FILE):
        with open(FACES_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_known_faces(data):
    with open(FACES_FILE, 'w') as f:
        json.dump(data, f, indent=4)

class FaceRegistrationApp:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)
        self.window.configure(bg="#2E2E2E")
        
        # Title Label
        title_lbl = tk.Label(window, text="👤 Register New Face", font=("Helvetica", 18, "bold"), bg="#2E2E2E", fg="white")
        title_lbl.pack(pady=10)

        # Initialize Camera
        self.cap = cv2.VideoCapture(0)
        
        # Camera Canvas
        self.canvas = tk.Canvas(window, width=640, height=480, bg="black", highlightthickness=0)
        self.canvas.pack(pady=5)
        
        # Input Frame
        input_frame = tk.Frame(window, bg="#2E2E2E")
        input_frame.pack(pady=10)
        
        lbl_font = ("Helvetica", 12)
        tk.Label(input_frame, text="Name:", font=lbl_font, bg="#2E2E2E", fg="white").grid(row=0, column=0, padx=5, pady=5, sticky="e")
        self.name_entry = tk.Entry(input_frame, font=lbl_font, width=20)
        self.name_entry.grid(row=0, column=1, padx=5, pady=5)
        
        tk.Label(input_frame, text="Relation:", font=lbl_font, bg="#2E2E2E", fg="white").grid(row=1, column=0, padx=5, pady=5, sticky="e")
        self.relation_entry = tk.Entry(input_frame, font=lbl_font, width=20)
        self.relation_entry.grid(row=1, column=1, padx=5, pady=5)
        
        # Capture Button
        self.btn_capture = tk.Button(
            window, 
            text="📸 Capture & Register", 
            command=self.capture_face, 
            bg="#4CAF50", 
            fg="white", 
            font=("Helvetica", 12, "bold"),
            relief=tk.FLAT,
            padx=20,
            pady=5
        )
        self.btn_capture.pack(pady=10)
        
        self.current_frame = None
        self.delay = 15
        self.update_frame()
        
        # Clean up camera on window close
        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            # Convert frame to PIL image
            cv_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.current_frame = cv_img # Save for capture
            
            # Convert to ImageTk format
            self.photo = ImageTk.PhotoImage(image=Image.fromarray(cv_img))
            self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)
            
        self.window.after(self.delay, self.update_frame)
        
    def capture_face(self):
        name = self.name_entry.get().strip()
        relation = self.relation_entry.get().strip()
        
        if not name or not relation:
            messagebox.showerror("Error", "Please enter both Name and Relation.")
            return

        self.btn_capture.config(text="Processing...", state=tk.DISABLED)
        self.window.update()
        
        # Capture a fresh frame synchronously to avoid thread/format issues
        ret, frame = self.cap.read()
        if not ret:
            messagebox.showerror("Error", "Could not capture frame from camera.")
            self.btn_capture.config(text="📸 Capture & Register", state=tk.NORMAL)
            return
            
        # Convert to 8-bit contiguous RGB image for dlib
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
            
        # Detect faces
        face_locations = face_recognition.face_locations(rgb_frame, model="hog")
        
        if len(face_locations) == 0:
            messagebox.showwarning("Warning", "No face found! Please look at the camera.")
            self.btn_capture.config(text="📸 Capture & Register", state=tk.NORMAL)
            return
        elif len(face_locations) > 1:
            messagebox.showwarning("Warning", "Multiple faces found! Ensure only YOU are in the frame.")
            self.btn_capture.config(text="📸 Capture & Register", state=tk.NORMAL)
            return
            
        # Extract embedding
        face_encoding = face_recognition.face_encodings(rgb_frame, face_locations)[0]
        
        # Save to database
        faces_db = load_known_faces()
        person_id = name.lower().replace(" ", "_")
        faces_db[person_id] = {
            "name": name,
            "relation": relation,
            "encoding": face_encoding.tolist()
        }
        
        save_known_faces(faces_db)
        messagebox.showinfo("Success", f"Successfully registered {name} ({relation})!")
        
        # Clear fields
        self.name_entry.delete(0, tk.END)
        self.relation_entry.delete(0, tk.END)
        self.btn_capture.config(text="📸 Capture & Register", state=tk.NORMAL)
        
    def on_closing(self):
        if self.cap.isOpened():
            self.cap.release()
        self.window.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = FaceRegistrationApp(root, "Facial Registration Dashboard")
    root.mainloop()
