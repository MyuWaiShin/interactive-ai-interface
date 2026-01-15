import io
import sys
import uuid
import wave
from dataclasses import dataclass
from typing import Optional

import numpy as np
import requests
import sounddevice as sd
from PyQt6.QtCore import (Qt, QThread, pyqtSignal, QTimer, QPropertyAnimation,
                          QEasingCurve, QSize, QRect)
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QTextEdit, QLabel, QLineEdit, QFrame, QScrollArea, QComboBox,
    QSplitter, QProgressBar
)
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
from PyQt6.QtCore import QUrl, QBuffer, QByteArray
from PyQt6.QtGui import QIcon, QFont, QPalette, QColor, QTextCursor


@dataclass
class Config:
    server_base_url: str
    token: str
    samplerate: int = 16000
    channels: int = 1


class TextWorker(QThread):
    """Worker for text-only chat (no audio)"""
    done = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, cfg: Config, session_id: str, text: str):
        super().__init__()
        self.cfg = cfg
        self.session_id = session_id
        self.text = text
        self._stop_requested = False

    def request_stop(self):
        self._stop_requested = True

    def run(self):
        try:
            if self._stop_requested:
                return

            self.progress.emit("🤔 Thinking...")
            url = f"{self.cfg.server_base_url}/v1/text-chat"
            data = {"session_id": self.session_id, "user_text": self.text}
            headers = {"X-Interface-Api-Token": self.cfg.token}

            r = requests.post(url, json=data, headers=headers, timeout=120)

            if self._stop_requested:
                return

            r.raise_for_status()
            payload = r.json()

            self.progress.emit("✓ Complete!")
            self.done.emit(payload)

        except Exception as e:
            if not self._stop_requested:
                self.error.emit(str(e))


class VoiceWorker(QThread):
    """Worker for voice input (STT + LLM, no TTS)"""
    done = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, cfg: Config, session_id: str, wav_bytes: bytes):
        super().__init__()
        self.cfg = cfg
        self.session_id = session_id
        self.wav_bytes = wav_bytes
        self._stop_requested = False

    def request_stop(self):
        self._stop_requested = True

    def run(self):
        try:
            if self._stop_requested:
                return

            self.progress.emit("📤 Sending audio...")
            url = f"{self.cfg.server_base_url}/v1/voice-turn"
            files = {"audio_file": ("user.wav", self.wav_bytes, "audio/wav")}
            data = {"session_id": self.session_id}
            headers = {"X-Interface-Api-Token": self.cfg.token}

            r = requests.post(url, files=files, data=data, headers=headers, timeout=120)

            if self._stop_requested:
                return

            r.raise_for_status()
            payload = r.json()

            self.progress.emit("✓ Complete!")
            self.done.emit(payload)

        except Exception as e:
            if not self._stop_requested:
                self.error.emit(str(e))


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


class MessageBubble(QFrame):
    """Custom message bubble widget"""
    def __init__(self, text: str, is_user: bool, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)

        # Light theme styling with lilac
        if is_user:
            self.setStyleSheet("""
                QFrame {
                    background-color: #c8b6e2;
                    color: #1a1a1a;
                    border-radius: 18px;
                    padding: 10px 15px;
                    margin: 5px 50px 5px 10px;
                }
            """)
        else:
            self.setStyleSheet("""
                QFrame {
                    background-color: #e8e4f3;
                    color: #1a1a1a;
                    border-radius: 18px;
                    padding: 10px 15px;
                    margin: 5px 10px 5px 50px;
                }
            """)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)

        # Icon + Text
        content_layout = QHBoxLayout()

        # Icon
        icon_label = QLabel("👤" if is_user else "🤖")
        icon_label.setFont(QFont("Segoe UI Emoji", 16))
        content_layout.addWidget(icon_label)

        # Message text
        self.message_label = QLabel(text)
        self.message_label.setWordWrap(True)
        self.message_label.setFont(QFont("Segoe UI", 10))
        self.message_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        content_layout.addWidget(self.message_label, 1)

        layout.addLayout(content_layout)
        self.setLayout(layout)

    def update_text(self, text: str):
        """Update the message text (for streaming)"""
        self.message_label.setText(text)


class VoiceAssistantV2(QWidget):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.session_id = uuid.uuid4().hex[:12]
        self.recording = False
        self.frames = []
        self.worker: Optional[QThread] = None
        self.current_mode = "text"  # "text", "voice", "both"

        self.setWindowTitle("🎙️ Voice Assistant")
        self.resize(900, 700)

        # Apply light theme
        self.apply_light_theme()

        # Main layout
        main_layout = QVBoxLayout()
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(15, 15, 15, 15)

        # Header with mode selector
        header = self.create_header()
        main_layout.addWidget(header)

        # Chat area (scrollable)
        self.chat_scroll = QScrollArea()
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setFrameShape(QFrame.Shape.NoFrame)

        self.chat_container = QWidget()
        self.chat_layout = QVBoxLayout()
        self.chat_layout.addStretch()
        self.chat_container.setLayout(self.chat_layout)
        self.chat_scroll.setWidget(self.chat_container)

        main_layout.addWidget(self.chat_scroll, 1)

        # Status/progress label (compact)
        self.status_label = QLabel("Ready")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("""
            QLabel {
                color: #7c5cba;
                font-size: 12px;
                padding: 5px;
            }
        """)
        main_layout.addWidget(self.status_label)

        # Input area
        input_area = self.create_input_area()
        main_layout.addWidget(input_area)

        self.setLayout(main_layout)

        # Media player for audio playback
        self.player = QMediaPlayer(self)
        self.audio_out = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_out)
        self.audio_buffer = None  # Keep buffer alive during playback

        # Audio stream
        self.stream = None

        # Recording animation timer
        self.recording_timer = QTimer()
        self.recording_timer.timeout.connect(self.update_recording_animation)
        self.recording_dots = 0

    def apply_light_theme(self):
        """Apply modern light theme with lilac colors"""
        self.setStyleSheet("""
            QWidget {
                background-color: #f5f5f7;
                color: #1a1a1a;
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            QPushButton {
                background-color: #9b87d9;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px 24px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #8a76c8;
            }
            QPushButton:pressed {
                background-color: #7965b7;
            }
            QPushButton:disabled {
                background-color: #d0d0d0;
                color: #8e8e93;
            }
            QLineEdit, QTextEdit {
                background-color: white;
                color: #1a1a1a;
                border: 2px solid #e0e0e0;
                border-radius: 8px;
                padding: 8px 12px;
                font-size: 13px;
            }
            QLineEdit:focus, QTextEdit:focus {
                border: 2px solid #9b87d9;
            }
            QLabel {
                color: #1a1a1a;
            }
            QComboBox {
                background-color: white;
                color: #1a1a1a;
                border: 2px solid #e0e0e0;
                border-radius: 6px;
                padding: 6px 12px;
            }
            QComboBox:hover {
                border: 2px solid #9b87d9;
            }
            QComboBox::drop-down {
                border: none;
            }
            QComboBox::down-arrow {
                image: none;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 5px solid #9b87d9;
                margin-right: 5px;
            }
            QScrollArea {
                border: none;
                background-color: #f5f5f7;
            }
            QScrollBar:vertical {
                background-color: #e0e0e0;
                width: 10px;
                border-radius: 5px;
            }
            QScrollBar::handle:vertical {
                background-color: #9b87d9;
                border-radius: 5px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: #8a76c8;
            }
        """)

    def create_header(self):
        """Create header with title and mode selector"""
        header = QFrame()
        header.setStyleSheet("""
            QFrame {
                background-color: #ffffff;
                border-radius: 10px;
                padding: 10px;
            }
        """)

        layout = QHBoxLayout()

        # Title
        title = QLabel("🎙️ Voice Assistant")
        title.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
        title.setStyleSheet("color: #7c5cba;")
        layout.addWidget(title)

        layout.addStretch()

        # Mode selector
        mode_label = QLabel("Mode:")
        mode_label.setFont(QFont("Segoe UI", 11))
        layout.addWidget(mode_label)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["💬 Text Only", "🎤 Voice Only", "💬🎤 Text + Voice"])
        self.mode_combo.setCurrentIndex(0)
        self.mode_combo.currentIndexChanged.connect(self.on_mode_changed)
        self.mode_combo.setMinimumWidth(150)
        layout.addWidget(self.mode_combo)

        header.setLayout(layout)
        return header

    def create_input_area(self):
        """Create input area with text input and toggle button"""
        input_frame = QFrame()
        input_frame.setStyleSheet("""
            QFrame {
                background-color: #ffffff;
                border-radius: 10px;
                padding: 10px;
            }
        """)

        layout = QVBoxLayout()
        layout.setSpacing(10)

        # Text input row
        text_row = QHBoxLayout()

        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText("Type your message here...")
        self.text_input.returnPressed.connect(self.on_send_text)
        self.text_input.setMinimumHeight(40)
        text_row.addWidget(self.text_input, 1)

        layout.addLayout(text_row)

        # Buttons row
        button_row = QHBoxLayout()

        # Main toggle button (record/send or just send)
        self.toggle_button = QPushButton("📤 Send")
        self.toggle_button.clicked.connect(self.on_toggle_button_clicked)
        self.toggle_button.setMinimumHeight(45)
        self.toggle_button.setMinimumWidth(150)
        button_row.addWidget(self.toggle_button)

        # Stop button
        self.stop_button = QPushButton("⏹️ Stop")
        self.stop_button.clicked.connect(self.on_stop_clicked)
        self.stop_button.setEnabled(False)
        self.stop_button.setMinimumHeight(45)
        self.stop_button.setStyleSheet("""
            QPushButton {
                background-color: #d9534f;
            }
            QPushButton:hover {
                background-color: #c9302c;
            }
            QPushButton:disabled {
                background-color: #d0d0d0;
            }
        """)
        button_row.addWidget(self.stop_button)

        layout.addLayout(button_row)

        input_frame.setLayout(layout)
        return input_frame

    def on_mode_changed(self, index):
        """Handle mode changes"""
        modes = ["text", "voice", "both"]
        self.current_mode = modes[index]

        # Update toggle button text based on mode
        if self.current_mode == "text":
            self.toggle_button.setText("📤 Send")
            self.text_input.setEnabled(True)
        elif self.current_mode == "voice":
            self.toggle_button.setText("🎤 Record")
            self.text_input.setEnabled(False)
            self.text_input.setPlaceholderText("Voice mode - recording only")
        else:  # both
            self.toggle_button.setText("🎤 Record / 📤 Send")
            self.text_input.setEnabled(True)

    def on_toggle_button_clicked(self):
        """Handle the toggle button click"""
        if self.current_mode == "text":
            # Text mode: just send text
            self.on_send_text()
        elif self.current_mode == "voice":
            # Voice mode: toggle recording
            if self.recording:
                self.stop_recording()
            else:
                self.start_recording()
        else:  # both
            # Both mode: if there's text, send it; otherwise record
            if self.text_input.text().strip():
                self.on_send_text()
            else:
                if self.recording:
                    self.stop_recording()
                else:
                    self.start_recording()

    def start_recording(self):
        """Start audio recording"""
        self.recording = True
        self.frames = []

        # Update button appearance
        self.toggle_button.setText("🔴 Recording")
        self.toggle_button.setStyleSheet("""
            QPushButton {
                background-color: #d9534f;
                animation: pulse 1s infinite;
            }
            QPushButton:hover {
                background-color: #c9302c;
            }
        """)

        # Start animation
        self.recording_dots = 0
        self.recording_timer.start(500)

        # Start audio stream
        self.stream = sd.InputStream(
            samplerate=self.cfg.samplerate,
            channels=self.cfg.channels,
            dtype=np.float32,
            callback=self.audio_callback
        )
        self.stream.start()

    def stop_recording(self):
        """Stop recording and send audio"""
        self.recording = False
        self.recording_timer.stop()

        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None

        # Reset button
        self.restore_toggle_button()

        if len(self.frames) > 0:
            # Convert to audio and send
            audio_data = np.concatenate(self.frames, axis=0)
            wav_bytes = pcm_to_wav_bytes(audio_data, self.cfg.samplerate)

            # Add user message bubble (for voice)
            self.add_message("🎤 [Voice message]", is_user=True)

            # Start worker
            self.worker = VoiceWorker(self.cfg, self.session_id, wav_bytes)
            self.worker.progress.connect(self.update_status)
            self.worker.done.connect(self.on_voice_response)
            self.worker.error.connect(self.on_error)
            self.worker.start()

            self.stop_button.setEnabled(True)
            self.toggle_button.setEnabled(False)

    def restore_toggle_button(self):
        """Restore toggle button to normal state"""
        if self.current_mode == "text":
            self.toggle_button.setText("📤 Send")
        elif self.current_mode == "voice":
            self.toggle_button.setText("🎤 Record")
        else:
            self.toggle_button.setText("🎤 Record / 📤 Send")

        # Reset to normal lilac color
        self.toggle_button.setStyleSheet("")

    def update_recording_animation(self):
        """Update recording animation"""
        self.recording_dots = (self.recording_dots + 1) % 4
        dots = "." * self.recording_dots
        self.toggle_button.setText(f"🔴 Recording{dots}")

    def audio_callback(self, indata, frames, time_info, status):
        """Callback for audio stream"""
        if self.recording:
            self.frames.append(indata.copy())

    def on_send_text(self):
        """Send text message"""
        text = self.text_input.text().strip()
        if not text:
            return

        # Add user message
        self.add_message(text, is_user=True)
        self.text_input.clear()

        # Start worker
        self.worker = TextWorker(self.cfg, self.session_id, text)
        self.worker.progress.connect(self.update_status)
        self.worker.done.connect(self.on_text_response)
        self.worker.error.connect(self.on_error)
        self.worker.start()

        self.stop_button.setEnabled(True)
        self.toggle_button.setEnabled(False)
        self.text_input.setEnabled(False)

    def on_stop_clicked(self):
        """Stop the current request"""
        if self.worker:
            if hasattr(self.worker, 'request_stop'):
                self.worker.request_stop()
            self.worker.quit()
            self.worker.wait()
            self.worker = None

        self.stop_button.setEnabled(False)
        self.toggle_button.setEnabled(True)
        self.text_input.setEnabled(self.current_mode != "voice")
        self.update_status("Cancelled")

    def add_message(self, text: str, is_user: bool):
        """Add a message bubble to chat"""
        bubble = MessageBubble(text, is_user)
        # Insert before the stretch
        self.chat_layout.insertWidget(self.chat_layout.count() - 1, bubble)

        # Scroll to bottom
        QTimer.singleShot(100, lambda: self.chat_scroll.verticalScrollBar().setValue(
            self.chat_scroll.verticalScrollBar().maximum()
        ))

    def update_status(self, status: str):
        """Update status label"""
        self.status_label.setText(status)

    def on_text_response(self, payload: dict):
        """Handle text response"""
        assistant_text = payload.get("assistant_text", "")
        self.add_message(assistant_text, is_user=False)

        self.worker = None
        self.stop_button.setEnabled(False)
        self.toggle_button.setEnabled(True)
        self.text_input.setEnabled(self.current_mode != "voice")
        self.update_status("Ready")

    def on_voice_response(self, payload: dict):
        """Handle voice input response (text + audio)"""
        transcript = payload.get("transcript", "")
        assistant_text = payload.get("assistant_text", "")
        audio_url = payload.get("audio_url", "")

        # Show what was transcribed
        if transcript and transcript != "🎤 [Voice message]":
            # Update the voice message bubble with the actual transcript
            if self.chat_layout.count() > 1:
                last_widget = self.chat_layout.itemAt(self.chat_layout.count() - 2).widget()
                if isinstance(last_widget, MessageBubble):
                    last_widget.update_text(f"🎤 \"{transcript}\"")

        # Add assistant's text response
        self.add_message(assistant_text, is_user=False)
        
        # Play audio response if available
        if audio_url:
            full_url = f"{self.cfg.server_base_url}{audio_url}"
            # Since QMediaPlayer in PyQt6 with HTTP headers is tricky, we'll download and play
            self.play_audio_from_url(full_url)

        self.worker = None
        self.stop_button.setEnabled(False)
        self.toggle_button.setEnabled(True)
        self.text_input.setEnabled(self.current_mode != "voice")
        self.update_status("Ready")

    def play_audio_from_url(self, url: str):
        """Download and play audio"""
        try:
            self.update_status("🔊 Playing audio...")
            headers = {"X-Interface-Api-Token": self.cfg.token}
            r = requests.get(url, headers=headers)
            r.raise_for_status()
            audio_data = r.content
            
            # Create QBuffer
            self.audio_buffer = QBuffer()
            self.audio_buffer.setData(QByteArray(audio_data))
            self.audio_buffer.open(QBuffer.OpenModeFlag.ReadOnly)
            
            self.player.setSourceDevice(self.audio_buffer, QUrl(url))
            self.player.play()
        except Exception as e:
            print(f"Audio playback error: {e}")
            self.update_status("Audio playback failed")

    def on_error(self, error_msg: str):
        """Handle errors"""
        self.add_message(f"❌ Error: {error_msg}", is_user=False)
        self.worker = None
        self.stop_button.setEnabled(False)
        self.toggle_button.setEnabled(True)
        self.text_input.setEnabled(self.current_mode != "voice")
        self.update_status("Error occurred")


def main():
    cfg = Config(
        server_base_url="http://127.0.0.1:8000",
        token="mws-ai-interface",
    )

    app = QApplication(sys.argv)
    window = VoiceAssistantV2(cfg)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()