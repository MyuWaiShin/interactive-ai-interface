import io
import sys
import uuid
import wave
from dataclasses import dataclass

import numpy as np
import requests
import sounddevice as sd
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QTextEdit, QLabel, QLineEdit
)
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
from PyQt6.QtCore import QUrl
from PyQt6.QtCore import QBuffer, QByteArray


@dataclass
class Config:
    server_base_url: str   #192.168.30.1"
    token: str             # same as INTERFACE_API_TOKEN on backend
    samplerate: int = 16000
    channels: int = 1


def pcm_to_wav_bytes(pcm_float32: np.ndarray, samplerate: int) -> bytes:
    # Convert float32 [-1,1] to int16
    pcm_int16 = np.clip(pcm_float32, -1.0, 1.0)
    pcm_int16 = (pcm_int16 * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # int16
        wf.setframerate(samplerate)
        wf.writeframes(pcm_int16.tobytes())
    return buf.getvalue()


class Worker(QThread):
    done = pyqtSignal(dict, bytes)
    error = pyqtSignal(str)

    def __init__(self, cfg: Config, session_id: str, wav_bytes: bytes):
        super().__init__()
        self.cfg = cfg
        self.session_id = session_id
        self.wav_bytes = wav_bytes

    def run(self):
        try:
            url = f"{self.cfg.server_base_url}/v1/voice-turn"
            files = {"audio_file": ("user.wav", self.wav_bytes, "audio/wav")}
            data = {"session_id": self.session_id}
            headers = {"X-Interface-Api-Token": self.cfg.token}

            r = requests.post(url, files=files, data=data, headers=headers, timeout=120)
            r.raise_for_status()
            payload = r.json()

            # Fetch WAV audio
            audio_url = f"{self.cfg.server_base_url}{payload['audio_url']}"
            ar = requests.get(audio_url, headers=headers, timeout=120)
            ar.raise_for_status()
            wav = ar.content

            self.done.emit(payload, wav)

        except Exception as e:
            self.error.emit(str(e))


class VoiceAssistantUI(QWidget):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.session_id = uuid.uuid4().hex[:12]
        self.recording = False
        self.frames = []

        self.setWindowTitle("Voice Assistant (MVP)")
        self.resize(820, 520)

        layout = QVBoxLayout()

        # Server config row
        row = QHBoxLayout()
        row.addWidget(QLabel("Server URL:"))
        self.server_edit = QLineEdit(cfg.server_base_url)
        row.addWidget(self.server_edit)
        row.addWidget(QLabel("Session:"))
        self.session_edit = QLineEdit(self.session_id)
        self.session_edit.setFixedWidth(160)
        row.addWidget(self.session_edit)
        layout.addLayout(row)

        # Buttons
        btn_row = QHBoxLayout()
        self.btn_record = QPushButton("Record")
        self.btn_stop = QPushButton("Stop + Send")
        self.btn_stop.setEnabled(False)
        self.btn_new_session = QPushButton("New Session")
        btn_row.addWidget(self.btn_record)
        btn_row.addWidget(self.btn_stop)
        btn_row.addWidget(self.btn_new_session)
        layout.addLayout(btn_row)

        # Text areas
        self.transcript_box = QTextEdit()
        self.transcript_box.setReadOnly(True)
        self.assistant_box = QTextEdit()
        self.assistant_box.setReadOnly(True)

        layout.addWidget(QLabel("Transcript"))
        layout.addWidget(self.transcript_box, 1)
        layout.addWidget(QLabel("Assistant"))
        layout.addWidget(self.assistant_box, 1)

        # Player
        self.player = QMediaPlayer(self)
        self.audio_out = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_out)

        self.setLayout(layout)

        self.btn_record.clicked.connect(self.start_recording)
        self.btn_stop.clicked.connect(self.stop_and_send)
        self.btn_new_session.clicked.connect(self.new_session)

        self.stream = None
        self.worker = None

    def new_session(self):
        self.session_id = uuid.uuid4().hex[:12]
        self.session_edit.setText(self.session_id)
        self.transcript_box.clear()
        self.assistant_box.clear()

    def start_recording(self):
        self.frames = []
        self.recording = True

        self.btn_record.setEnabled(False)
        self.btn_stop.setEnabled(True)

        def callback(indata, frames, time_info, status):
            if status:
                # you can surface this in UI if you want
                pass
            self.frames.append(indata.copy())

        self.stream = sd.InputStream(
            samplerate=self.cfg.samplerate,
            channels=self.cfg.channels,
            dtype="float32",
            callback=callback,
        )
        self.stream.start()

    def stop_and_send(self):
        if not self.recording:
            return
        self.recording = False

        try:
            if self.stream:
                self.stream.stop()
                self.stream.close()
                self.stream = None
        finally:
            self.btn_record.setEnabled(True)
            self.btn_stop.setEnabled(False)

        if not self.frames:
            return

        audio = np.concatenate(self.frames, axis=0).reshape(-1)
        wav_bytes = pcm_to_wav_bytes(audio, self.cfg.samplerate)

        # Update config from UI
        self.cfg.server_base_url = self.server_edit.text().strip()
        self.session_id = self.session_edit.text().strip()

        self.assistant_box.append("\n[Sending audio...]")

        self.worker = Worker(self.cfg, self.session_id, wav_bytes)
        self.worker.done.connect(self.on_done)
        self.worker.error.connect(self.on_error)
        self.worker.start()

    def on_done(self, payload: dict, wav: bytes):
        self.transcript_box.append(payload.get("transcript", ""))
        self.assistant_box.append(payload.get("assistant_text", ""))

        # Play returned WAV from memory using QBuffer
        ba = QByteArray(wav)
        buf = QBuffer()
        buf.setData(ba)
        buf.open(QBuffer.OpenModeFlag.ReadOnly)

        # Keep buffer alive by attaching to self
        self._current_audio_buffer = buf

        self.player.setSourceDevice(buf)
        self.player.play()

        t = payload.get("timings", {})
        self.assistant_box.append(f"\n[timings ms: stt={t.get('stt_ms')} llm={t.get('llm_ms')} tts={t.get('tts_ms')} total~={t.get('total_ms_est')}]")

    def on_error(self, msg: str):
        self.assistant_box.append(f"\n[Error] {msg}")


def main():
    # Edit these:
    cfg = Config(
        server_base_url="http://127.0.0.1:8001",
        token="mws-ai-interface",
    )

    app = QApplication(sys.argv)
    w = VoiceAssistantUI(cfg)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
