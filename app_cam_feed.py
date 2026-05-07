import customtkinter as ctk
from PIL import Image, ImageTk, ImageDraw
import cv2
from face_recognition_cam_feed import FaceRecognition

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition Camera Feed")
        self.root.geometry("1280x720")
        self.root.resizable(False, False)
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # Main color palette
        self.bg_color = "#0f1419"
        self.card_color = "#1a2332"
        self.accent_color = "#3b82f6"
        self.success_color = "#22c55e"
        self.danger_color = "#ef4444"
        self.text_color = "#e2e8f0"

        # Camera dimensions (16:9 aspect ratio)
        self.cam_width = 1248
        self.cam_height = 702

        self.root.configure(bg=self.bg_color)

        self.face_recognition = None
        self.camera_opened = False
        self.anti_spoof_enabled = True  # Anti-spoofing enabled by default

        self.setup_ui()

    def setup_ui(self):
        # Main container frame - centered
        self.main_frame = ctk.CTkFrame(self.root, fg_color=self.bg_color)
        self.main_frame.pack(fill="both", expand=True)

        # Content container - for vertical centering
        self.content_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.content_frame.place(relx=0.5, rely=0.5, anchor="center")

        # Frame for video/camera area - rounded corners
        self.video_container = ctk.CTkFrame(
            self.content_frame,
            fg_color=self.card_color,
            corner_radius=16
        )
        self.video_container.pack()

        # Create default background (simple icon + background color)
        self.create_default_background()

        self.opencv_frame = ctk.CTkLabel(
            self.video_container,
            text='',
            image=self.default_photo,
            corner_radius=0
        )
        self.opencv_frame.pack()

        # Frame for buttons (transparent background)
        self.button_frame = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        self.button_frame.pack(pady=25)

        # Camera button
        self.cam_button = ctk.CTkButton(
            self.button_frame,
            text="Start Camera",
            width=140,
            height=36,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=self.accent_color,
            hover_color="#2563eb",
            corner_radius=6,
            command=self.toggle_camera
        )
        self.cam_button.pack(side="left", padx=6)

        # Separator
        self.separator = ctk.CTkLabel(self.button_frame, text="|", text_color="#4b5563", font=ctk.CTkFont(size=20))
        self.separator.pack(side="left", padx=15)

        # Anti-Spoofing Toggle
        self.spoof_label = ctk.CTkLabel(
            self.button_frame,
            text="Anti-Spoofing",
            font=ctk.CTkFont(size=13),
            text_color=self.text_color
        )
        self.spoof_label.pack(side="left", padx=(0, 10))

        self.spoof_switch = ctk.CTkSwitch(
            self.button_frame,
            text="",
            width=46,
            height=24,
            progress_color=self.success_color,
            button_color="#ffffff",
            button_hover_color="#e2e8f0",
            command=self.toggle_anti_spoof
        )
        self.spoof_switch.select()
        self.spoof_switch.pack(side="left")

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def create_default_background(self):
        """Simple background - solid color + face scan icon"""
        width, height = self.cam_width, self.cam_height

        # Solid background color
        img = Image.new('RGB', (width, height), '#1a2332')
        draw = ImageDraw.Draw(img)

        center_x, center_y = width // 2, height // 2

        # Face scan frame
        frame_size = 200
        frame_x = center_x - frame_size // 2
        frame_y = center_y - frame_size // 2
        corner_length = 45
        line_width = 3
        frame_color = (59, 130, 246)

        # Corner lines
        # Top left
        draw.line([(frame_x, frame_y), (frame_x + corner_length, frame_y)], fill=frame_color, width=line_width)
        draw.line([(frame_x, frame_y), (frame_x, frame_y + corner_length)], fill=frame_color, width=line_width)
        # Top right
        draw.line([(frame_x + frame_size - corner_length, frame_y), (frame_x + frame_size, frame_y)], fill=frame_color, width=line_width)
        draw.line([(frame_x + frame_size, frame_y), (frame_x + frame_size, frame_y + corner_length)], fill=frame_color, width=line_width)
        # Bottom left
        draw.line([(frame_x, frame_y + frame_size - corner_length), (frame_x, frame_y + frame_size)], fill=frame_color, width=line_width)
        draw.line([(frame_x, frame_y + frame_size), (frame_x + corner_length, frame_y + frame_size)], fill=frame_color, width=line_width)
        # Bottom right
        draw.line([(frame_x + frame_size, frame_y + frame_size - corner_length), (frame_x + frame_size, frame_y + frame_size)], fill=frame_color, width=line_width)
        draw.line([(frame_x + frame_size - corner_length, frame_y + frame_size), (frame_x + frame_size, frame_y + frame_size)], fill=frame_color, width=line_width)

        # Person silhouette
        person_color = (75, 85, 99)
        head_radius = 28
        draw.ellipse([center_x - head_radius, center_y - 55 - head_radius,
                      center_x + head_radius, center_y - 55 + head_radius], fill=person_color)
        draw.ellipse([center_x - 45, center_y - 10, center_x + 45, center_y + 55], fill=person_color)

        self.default_image = img
        self.default_photo = ImageTk.PhotoImage(self.default_image)

    def toggle_anti_spoof(self):
        """Toggle anti-spoofing feature on/off"""
        self.anti_spoof_enabled = self.spoof_switch.get()
        # Update FaceRecognition object's use_anti_spoofing value if camera is open
        if self.face_recognition is not None:
            self.face_recognition.use_anti_spoofing = self.anti_spoof_enabled

    def toggle_camera(self):
        if self.camera_opened:
            self.camera_opened = False
            self.cam_button.configure(text="Start Camera", fg_color=self.accent_color, hover_color="#2563eb")
            self.face_recognition.close_camera()
            self.opencv_frame.configure(image=self.default_photo)
        else:
            self.face_recognition = FaceRecognition(
                vgg_weights_path="models/pre_trained_models/vgg_face_weights.h5",
                classifier_model_path="models/my_trained_models/face_classifier_model_79p_20k_unknown.h5",
                dataset_path="dataset/train",
                anti_spoof_model_dir="resources/anti_spoof_models",
                use_anti_spoofing=self.anti_spoof_enabled
            )
            self.face_recognition.open_camera()
            self.face_recognition.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.face_recognition.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.camera_opened = True
            self.cam_button.configure(text="Stop Camera", fg_color=self.danger_color, hover_color="#dc2626")
            self.update_frame()

    def update_frame(self):
        if self.camera_opened:
            frame = self.face_recognition.get_frame()
            if frame is not None:
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img).resize((self.cam_width, self.cam_height), Image.LANCZOS)
                imgtk = ImageTk.PhotoImage(img)
                self.opencv_frame.imgtk = imgtk
                self.opencv_frame.configure(image=imgtk)
            self.root.after(10, self.update_frame)

    def on_closing(self):
        if self.camera_opened:
            self.face_recognition.close_camera()
        self.root.destroy()

if __name__ == "__main__":
    root = ctk.CTk()
    app = App(root)
    root.mainloop()
