import sys
import cv2
import base64
import requests
import numpy as np
import uuid
import wave
import io
from dataclasses import dataclass
from typing import Optional, Tuple
import sounddevice as sd

from PyQt6.QtCore import (Qt, QThread, pyqtSignal, QTimer, QSize, QByteArray, QBuffer, QUrl)
from PyQt6.QtGui import (QImage, QPixmap, QFont, QIcon, QAction)
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QLineEdit, QFrame, QScrollArea, QComboBox, QSplitter,
    QSizePolicy, QMessageBox
)

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
@dataclass
class Config:
    server_base_url: str
    token: str
    samplerate: int = 16000
    channels: int = 1

# -----------------------------------------------------------------------------
# Audio Utilities
# -----------------------------------------------------------------------------
def pcm_to_wav_bytes(pcm_float32: np.ndarray, samplerate: int) -> bytes:
    pcm_int16 = np.clip(pcm_float32, -1.0, 1.0)
    pcm_int16 = (pcm_int16 * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes(pcm_int16.tobytes())
    return buf.getvalue()

# -----------------------------------------------------------------------------
# Worker Threads
# -----------------------------------------------------------------------------
class VisionChatWorker(QThread):
    """Handles Text and Vision requests"""
    done = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, cfg: Config, session_id: str, text: str, image_bytes: Optional[bytes], model_mode: str):
        super().__init__()
        self.cfg = cfg
        self.session_id = session_id
        self.text = text
        self.image_bytes = image_bytes
        self.model_mode = model_mode
        self._stop_requested = False

    def request_stop(self):
        self._stop_requested = True

    def run(self):
        try:
            if self._stop_requested: return

            msg = "🤔 Thinking..."
            if self.image_bytes:
                msg = "👁️ Analyzing image..."
            self.progress.emit(msg)

            url = f"{self.cfg.server_base_url}/v1/text-chat"
            headers = {"X-Interface-Api-Token": self.cfg.token}
            
            data = {
                "session_id": self.session_id,
                "user_text": self.text,
                "model_mode": self.model_mode
            }

            # Add image if present
            if self.image_bytes:
                img_b64 = base64.b64encode(self.image_bytes).decode('utf-8')
                data["image_data"] = img_b64

            if self._stop_requested: return
            
            # Request
            r = requests.post(url, json=data, headers=headers, timeout=60)
            
            if self._stop_requested: return
            r.raise_for_status()
            
            payload = r.json()
            self.progress.emit("✓ Done")
            self.done.emit(payload)

        except Exception as e:
            if not self._stop_requested:
                self.error.emit(str(e))


class VoiceWorker(QThread):
    """Handles Voice-to-Voice requests (now with optional Vision)"""
    done = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, cfg: Config, session_id: str, wav_bytes: bytes, image_bytes: Optional[bytes] = None):
        super().__init__()
        self.cfg = cfg
        self.session_id = session_id
        self.wav_bytes = wav_bytes
        self.image_bytes = image_bytes
        self._stop_requested = False

    def request_stop(self):
        self._stop_requested = True

    def run(self):
        try:
            if self._stop_requested: return

            self.progress.emit("📤 Sending audio...")
            url = f"{self.cfg.server_base_url}/v1/voice-turn"
            headers = {"X-Interface-Api-Token": self.cfg.token}
            files = {"audio_file": ("user.wav", self.wav_bytes, "audio/wav")}
            data = {"session_id": self.session_id}
            
            if self.image_bytes:
                img_b64 = base64.b64encode(self.image_bytes).decode('utf-8')
                data["image_data"] = img_b64

            r = requests.post(url, files=files, data=data, headers=headers, timeout=120)

            if self._stop_requested: return
            r.raise_for_status()
            
            payload = r.json()
            self.progress.emit("✓ Done")
            self.done.emit(payload)

        except Exception as e:
            if not self._stop_requested:
                self.error.emit(str(e))

# -----------------------------------------------------------------------------
# UI Components
# -----------------------------------------------------------------------------
class CameraWidget(QLabel):
    """Displays webcam feed"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 300)
        self.setStyleSheet("background-color: #000; border-radius: 12px;")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setText("Camera Off")
        
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.current_frame = None  # Holds raw bytes (jpg)
        
    def start_camera(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            # Optimize for webcam
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.timer.start(30) # ~30 FPS

    def stop_camera(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None
        self.setText("Camera Off")
        self.current_frame = None

    def update_frame(self):
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # Convert to RGB for Qt
                rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
                
                # Scale to fit label
                scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
                    self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
                self.setPixmap(scaled_pixmap)
                
                # Store frame for sending (encode as jpg)
                _, buffer = cv2.imencode('.jpg', frame)
                self.current_frame = buffer.tobytes()


class MessageBubble(QFrame):
    """Chat message bubble"""
    def __init__(self, text: str, is_user: bool, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        
        # Determine colors
        bg_color = "#E3F2FD" if is_user else "#FFFFFF"
        text_color = "#1565C0" if is_user else "#333333"
        border_color = "#BBDEFB" if is_user else "#E0E0E0"
        align = Qt.AlignmentFlag.AlignRight if is_user else Qt.AlignmentFlag.AlignLeft
        
        self.setStyleSheet(f"""
            QFrame {{
                background-color: {bg_color};
                border: 1px solid {border_color};
                border-radius: 16px;
                padding: 12px;
                margin: 4px;
            }}
            QLabel {{
                color: {text_color};
                background: transparent;
                border: none;
            }}
        """)
        
        layout = QHBoxLayout()
        layout.setContentsMargins(5, 5, 5, 5)
        
        label = QLabel(text)
        label.setWordWrap(True)
        label.setFont(QFont("Segoe UI", 11))
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        
        layout.addWidget(label)
        self.setLayout(layout)

# -----------------------------------------------------------------------------
# Main Application
# -----------------------------------------------------------------------------
class DesktopAppV3(QWidget):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.session_id = uuid.uuid4().hex[:12]
        self.worker = None
        
        # Audio
        self.recording = False
        self.frames = []
        self.audio_stream = None
        self.player = QMediaPlayer()
        self.audio_out = QAudioOutput()
        self.player.setAudioOutput(self.audio_out)
        self.audio_buffer = None
        
        # Staged Image
        self.staged_image_bytes = None

        self.init_ui()
        
    def closeEvent(self, event):
        """Handle app closure to prevent crashes"""
        self.stop_all_workers()
        event.accept()

    def stop_all_workers(self):
        """Safely stop all running threads"""
        if self.worker:
            if hasattr(self.worker, 'request_stop'):
                self.worker.request_stop()
            self.worker.quit()
            self.worker.wait()
            self.worker = None

        if hasattr(self, 'camera_widget'):
            self.camera_widget.stop_camera()

        
    def init_ui(self):
        self.setWindowTitle("Interactive AI Interface V3.1 (Vision + Audio)")
        self.resize(1200, 800)
        self.apply_theme()
        
        # Main Layout: Splitter (Left: Vision, Right: Chat)
        main_layout = QHBoxLayout()
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # --- LEFT PANEL: VISION ---
        left_panel = QFrame()
        left_layout = QVBoxLayout()
        
        # Camera Feed
        self.camera_widget = CameraWidget()
        self.camera_widget.start_camera() # Auto start
        left_layout.addWidget(self.camera_widget, stretch=1)
        
        # Camera Controls
        cam_ctrl_layout = QHBoxLayout()
        self.cam_toggle_btn = QPushButton("Turn Off Camera")
        self.cam_toggle_btn.clicked.connect(self.toggle_camera)
        cam_ctrl_layout.addWidget(self.cam_toggle_btn)
        left_layout.addLayout(cam_ctrl_layout)
        
        # Model Selector
        files_layout = QHBoxLayout()
        files_layout.addWidget(QLabel("Vision Model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(["YOLOv8 (Fast/Local)", "Claude 3.5 (Smart/Detailed)"])
        files_layout.addWidget(self.model_combo)
        left_layout.addLayout(files_layout)
        
        # Actions
        actions_layout = QHBoxLayout()
        
        # "Add IMG to Chat" button
        self.add_img_btn = QPushButton("📷 Add Img to Chat")
        self.add_img_btn.setToolTip("Captures current frame and attaches it to your next message")
        self.add_img_btn.clicked.connect(self.stage_current_frame)
        
        actions_layout.addWidget(self.add_img_btn)
        left_layout.addLayout(actions_layout)
        
        left_panel.setLayout(left_layout)
        splitter.addWidget(left_panel)
        
        # --- RIGHT PANEL: CHAT ---
        right_panel = QFrame()
        right_layout = QVBoxLayout()
        
        # Chat History
        self.chat_scroll = QScrollArea()
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.chat_container = QWidget()
        self.chat_vbox = QVBoxLayout()
        self.chat_vbox.addStretch()
        self.chat_container.setLayout(self.chat_vbox)
        self.chat_scroll.setWidget(self.chat_container)
        right_layout.addWidget(self.chat_scroll, stretch=1)
        
        # Staged Image Preview
        self.staged_img_preview = QLabel()
        self.staged_img_preview.setFixedHeight(0) # Hidden by default
        self.staged_img_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.staged_img_preview.setStyleSheet("border: 2px dashed #ccc; border-radius: 8px; margin: 5px;")
        right_layout.addWidget(self.staged_img_preview)
        
        # Status Bar
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("color: #666; font-size: 11px;")
        right_layout.addWidget(self.status_label)
        
        # Input Area
        input_frame = QFrame()
        input_hbox = QHBoxLayout()
        input_hbox.setContentsMargins(0,0,0,0)
        
        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText("Type or 'Find my phone'...")
        self.text_input.returnPressed.connect(self.on_send_text)
        input_hbox.addWidget(self.text_input, stretch=1)
        
        # Send Icon Button
        self.send_btn = QPushButton("➤")
        self.send_btn.setFixedWidth(40)
        self.send_btn.setToolTip("Send Text")
        self.send_btn.clicked.connect(self.on_send_text)
        input_hbox.addWidget(self.send_btn)
        
        self.record_btn = QPushButton("🎤 Hold to Record")
        self.record_btn.clicked.connect(self.toggle_recording)
        input_hbox.addWidget(self.record_btn)

        self.stop_btn = QPushButton("🛑 Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.setFixedWidth(80)
        self.stop_btn.clicked.connect(self.on_stop_clicked)
        self.stop_btn.setStyleSheet("background-color: #FFCDD2; color: #C62828;")
        input_hbox.addWidget(self.stop_btn)
        
        input_frame.setLayout(input_hbox)
        right_layout.addWidget(input_frame)
        
        right_panel.setLayout(right_layout)
        splitter.addWidget(right_panel)
        
        # Set splitter sizes
        splitter.setSizes([480, 720])
        splitter.setHandleWidth(2)
        
        main_layout.addWidget(splitter)
        self.setLayout(main_layout)

        # Recording Timer
        self.rec_timer = QTimer()
        self.rec_timer.timeout.connect(self.on_rec_timer)
        self.rec_dots = 0

    def apply_theme(self):
        self.setStyleSheet("""
            QWidget {
                background-color: #FAFAFA;
                font-family: 'Segoe UI', sans-serif;
                font-size: 14px;
            }
            QPushButton {
                background-color: #FFFFFF;
                border: 1px solid #DADCE0;
                border-radius: 6px;
                padding: 6px 12px;
                color: #3C4043;
            }
            QPushButton:hover {
                background-color: #F1F3F4;
            }
            QPushButton:pressed {
                background-color: #E8EAED;
            }
            QLineEdit {
                background-color: #FFFFFF;
                border: 1px solid #DADCE0;
                border-radius: 20px;
                padding: 8px 16px;
            }
            QLineEdit:focus {
                border: 1px solid #1967D2;
            }
        """)

    # -------------------------------------------------------------------------
    # Actions
    # -------------------------------------------------------------------------
    def toggle_camera(self):
        if self.camera_widget.cap:
            self.camera_widget.stop_camera()
            self.cam_toggle_btn.setText("Turn On Camera")
        else:
            self.camera_widget.start_camera()
            self.cam_toggle_btn.setText("Turn Off Camera")

    def stage_current_frame(self):
        frame_bytes = self.camera_widget.current_frame
        if not frame_bytes:
            self.add_message("❌ No camera feed!", False)
            return
            
        self.staged_image_bytes = frame_bytes
        
        # Show small preview
        nparr = np.frombuffer(frame_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is not None:
             rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
             h, w, ch = rgb_image.shape
             qt_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format.Format_RGB888)
             pix = QPixmap.fromImage(qt_image).scaled(200, 100, Qt.AspectRatioMode.KeepAspectRatio)
             self.staged_img_preview.setPixmap(pix)
             self.staged_img_preview.setFixedHeight(120)

    def clear_staged_image(self):
        self.staged_image_bytes = None
        self.staged_img_preview.clear()
        self.staged_img_preview.setFixedHeight(0)

    def add_message(self, text: str, is_user: bool):
        bubble = MessageBubble(text, is_user)
        self.chat_vbox.insertWidget(self.chat_vbox.count()-1, bubble)
        QTimer.singleShot(50, lambda: self.chat_scroll.verticalScrollBar().setValue(
            self.chat_scroll.verticalScrollBar().maximum()
        ))

    def on_stop_clicked(self):
        # 1. Update status
        self.status_label.setText("Stopping...")
        self.add_message("🛑 Stopping...", False) # Visual feedback in chat
        
        # 2. Stop Workers
        self.stop_all_workers()

        # 3. Stop Audio Playback
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.stop()

        # 4. Stop Recording
        if self.recording:
            self.stop_recording(cancel=True)

        # 5. Restore UI
        QTimer.singleShot(500, lambda: self.status_label.setText("Ready"))
        self.stop_btn.setEnabled(False)
        self.record_btn.setEnabled(True)
        self.text_input.setEnabled(True)
        self.send_btn.setEnabled(True)

    def get_model_mode(self):
        idx = self.model_combo.currentIndex()
        if idx == 0: return "yolo"
        if idx == 1: return "claude"
        return "yolo" # default

    def on_send_text(self):
        text = self.text_input.text().strip()
        if not text and not self.staged_image_bytes: return
        self.text_input.clear()
        
        # Use staged image OR current frame if none staged? 
        # User asked for "Add img to chat" workflow.
        # But if they haven't added one, and they say "Look at this", maybe we should auto-grab?
        # Let's stick to EXPLICIT staged image usage OR implicit if empty?
        # User said "it should be able to capture image and tell me what it is". 
        # Implementation: If staged image exists, use it. IF NOT, and text queries vision, grab current.
        
        image_bytes = self.staged_image_bytes
        if not image_bytes:
             # Auto-grab logic for convenience
             vision_keywords = ["see", "look", "what is", "find", "where", "show", "read", "describe", "holding"]
             if any(k in text.lower() for k in vision_keywords) and (self.camera_widget.current_frame is not None):
                 image_bytes = self.camera_widget.current_frame
        
        # Clear staged after use
        self.clear_staged_image()
        
        self.add_message(text, True)
        self.start_vision_worker(text, image_bytes)

    def start_vision_worker(self, text, image_bytes):
        # Stop existing worker if any
        if self.worker:
            self.stop_all_workers()

        self.status_label.setText("Sending...")
        self.stop_btn.setEnabled(True)
        self.text_input.setEnabled(False)
        self.send_btn.setEnabled(False)
        
        self.worker = VisionChatWorker(self.cfg, self.session_id, text, image_bytes, self.get_model_mode())
        self.worker.progress.connect(self.status_label.setText)
        self.worker.done.connect(self.on_worker_done)
        self.worker.error.connect(self.on_worker_error)
        self.worker.start()

    def on_worker_done(self, payload):
        self.worker = None
        self.stop_btn.setEnabled(False)
        self.text_input.setEnabled(True)
        self.send_btn.setEnabled(True)
        self.text_input.setFocus()
        self.status_label.setText("Ready")
        
        ans = payload.get("assistant_text", "")
        self.add_message(ans, False)

    def on_worker_error(self, err):
        self.worker = None
        self.stop_btn.setEnabled(False)
        self.text_input.setEnabled(True)
        self.send_btn.setEnabled(True)
        self.status_label.setText("Error")
        self.add_message(f"❌ Error: {err}", False)

    # -------------------------------------------------------------------------
    # Voice Handling
    # -------------------------------------------------------------------------
    def toggle_recording(self):
        if self.recording:
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self):
        self.recording = True
        self.frames = []
        self.record_btn.setText("🔴 Recording...")
        self.record_btn.setStyleSheet("background-color: #FFCDD2; color: #C62828;")
        self.stop_btn.setEnabled(True)
        
        self.audio_stream = sd.InputStream(
            samplerate=self.cfg.samplerate,
            channels=self.cfg.channels,
            dtype=np.float32,
            callback=self.audio_callback
        )
        self.audio_stream.start()
        self.rec_timer.start(500)

    def stop_recording(self, cancel=False):
        self.recording = False
        self.rec_timer.stop()
        if self.audio_stream:
            self.audio_stream.stop()
            self.audio_stream.close()
            self.audio_stream = None
            
        self.record_btn.setText("🎤 Hold to Record")
        self.record_btn.setStyleSheet("")
        
        if cancel:
            return

        if not self.frames:
            return

        # Prepare Image (Staged OR Current)
        image_bytes = self.staged_image_bytes
        if not image_bytes and self.camera_widget.current_frame:
            # If no staged, always grab current frame for voice context (Robot needs to see!)
            image_bytes = self.camera_widget.current_frame
            
        # Clear staged
        self.clear_staged_image()

        # Process Audio
        audio_data = np.concatenate(self.frames, axis=0)
        wav_bytes = pcm_to_wav_bytes(audio_data, self.cfg.samplerate)
        
        # Start Worker
        self.start_voice_worker(wav_bytes, image_bytes)

    def audio_callback(self, indata, frames, time, status):
        if self.recording:
            self.frames.append(indata.copy())

    def on_rec_timer(self):
        self.rec_dots = (self.rec_dots + 1) % 4
        self.record_btn.setText(f"🔴 Recording{'.' * self.rec_dots}")

    def start_voice_worker(self, wav_bytes, image_bytes=None):
        # Stop existing worker if any
        if self.worker:
            self.stop_all_workers()

        self.status_label.setText("Sending Audio...")
        self.stop_btn.setEnabled(True)
        self.worker = VoiceWorker(self.cfg, self.session_id, wav_bytes, image_bytes)
        self.worker.progress.connect(self.status_label.setText)
        self.worker.done.connect(self.on_voice_done)
        self.worker.error.connect(self.on_worker_error)
        self.worker.start()

    def on_voice_done(self, payload):
        self.worker = None
        self.stop_btn.setEnabled(False)
        self.status_label.setText("Ready")
        
        transcript = payload.get("transcript", "")
        ans = payload.get("assistant_text", "")
        audio_url = payload.get("audio_url", "")
        
        if transcript:
            self.add_message(f"🎤 {transcript}", True)
        self.add_message(ans, False)
        
        if audio_url:
            self.play_audio(f"{self.cfg.server_base_url}{audio_url}")

    def play_audio(self, url):
        try:
            headers = {"X-Interface-Api-Token": self.cfg.token}
            r = requests.get(url, headers=headers)
            r.raise_for_status()
            
            self.audio_buffer = QBuffer()
            self.audio_buffer.setData(QByteArray(r.content))
            self.audio_buffer.open(QBuffer.OpenModeFlag.ReadOnly)
            
            self.player.setSourceDevice(self.audio_buffer, QUrl(url))
            self.player.play()
        except Exception as e:
            print(f"Audio Playback Error: {e}")


def main():
    cfg = Config(
        server_base_url="http://127.0.0.1:8000",
        token="mws-ai-interface",
    )
    app = QApplication(sys.argv)
    window = DesktopAppV3(cfg)
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
