# 🎙️ Interactive AI Interface (V3 Vision)

A modular AI assistant with **Vision**, **Voice**, and **Smart Caching**. Supports hybrid intelligence (Claude 4.5 + YOLO) or offline mode.

## 🌟 Features
- **Voice-to-Voice**: Talk naturally, get audio responses.
- **Vision**: "See" your world with **YOLOv8** (Instant/Local) or **Claude 3.5 Vision** (Deep analysis).
- **Smart Caching**: Saves API costs by remembering recent visual queries.
- **Robot Ready**: Returns spatial descriptions ("on the left") for robotic integration.

## 🚀 Quick Start (Hybrid Mode)

### 1. Prerequisites
- Python 3.10+
- A Webcam
- Anthropic API Key (for Claude)

### 2. Install All Dependencies
Open your terminal in the project root:
```bash
# Install backend and frontend requirements
pip install -r hybrid_server/requirements.txt
pip install -r apps/requirements.txt
```

### 3. Setup Configuration
Create a `.env` file in `hybrid_server/` (see `.env.example`):
```env
INTERFACE_API_TOKEN=mws-ai-interface
ANTHROPIC_API_KEY=sk-ant-...  # Your key here
```

### 4. Run the Backend
```bash
python hybrid_server/server.py
```
> *Note: First run will download the YOLOv8 Medium model (~50MB) automatically.*

### 5. Run the V3 App
Open a **new** terminal window:
```bash
python apps/desktop_app_v3.py
```

## 🛠️ Troubleshooting

### "QThread: Destroyed while thread is still running"
- **Cause**: Closing the app or stopping a process while a thread is active.
- **Fix**: We updated V3.1 to handle this safely. Please restart the app.

### "No camera feed"
- Ensure no other application (Zoom, Teams) is using your webcam.
- Check if `opencv-python` is installed (`pip install opencv-python`).

### Latency / Speed
- **YOLO (Find objects)**: Should be instant (<100ms) as it runs locally.
- **Claude (Analysis)**: Takes 2-5s depending on internet/API.
- **Voice**: ~1-2s latency is normal for this architecture (Record -> Upload -> Transcribe -> Think -> Speak).

### GIT & Models
- YOLO models (`*.pt`) are ignored by git to keep the repo light. They will download automatically when you start the server.

## 📂 Project Structure
- `apps/`: Desktop Client (PyQt6).
- `hybrid_server/`: Fast API Backend (Claude, Whisper, PiperTTS, YOLO).
- `offline_server/`: Alternative backend using Ollama (Privacy focused).
