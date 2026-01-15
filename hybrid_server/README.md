# 🧠 Hybrid Interactive AI Server

This backend combines the **intelligence of the cloud** with the **speed and privacy of local audio**.

## 🏗️ Architecture

```
🎤 User Audio (Client)
      ⬇️
[FastAPI Server] (Port 8000)
      ⬇️
1. 👂 STT: Faster Whisper (Local CPU/GPU)
   * Converts speech to text locally.
      ⬇️
2. 🧠 LLM: Anthropic Claude 4.5 Sonnet (Cloud API)
   * Understands intent & generates reply.
      ⬇️
3. 🗣️ TTS: Piper TTS (Local CPU)
   * Converting text to natural speech locally.
      ⬇️
🔊 Audio Response (Client)
```

## 📦 Software Used
*   **FastAPI**: High-performance web server.
*   **Anthropic API**: Access to Claude 4.5 Sonnet.
*   **Faster-Whisper**: Local speech recognition (supports GPU).
*   **Piper TTS**: Neural text-to-speech (fast and high quality).

## 🚀 Setup & Execution

### 1. Install Dependencies
Open a terminal in this folder:
```bash
cd hybrid_server
pip install -r requirements.txt
```

### 2. Configuration
1.  Create your `.env` file:
    ```bash
    cp .env.example .env
    ```
2.  Edit `.env`:
    *   `ANTHROPIC_API_KEY`: Paste your key from [console.anthropic.com](https://console.anthropic.com).
    *   `WHISPER_MODEL`: `base` (default) or `small`/`medium`.
    *   `PIPER_VOICE`: `en_US-lessac-medium` (default).

### 3. Run the Server
```bash
# Make sure you are inside the hybrid_server directory
python -m uvicorn server:app --reload --host 0.0.0.0 --port 8000
```
*Wait for "Application startup complete" before running the client.*

## 🔧 Troubleshooting

### "401 Unauthorized"
*   **Cause**: The token in `.env` doesn't match the client.
*   **Fix**: Ensure `INTERFACE_API_TOKEN` in `.env` matches the `token` in `apps/desktop_app_v2.py`.

### "Piper TTS download failed (404)"
*   **Cause**: Invalid voice name or internet issue.
*   **Fix**: We use a robust HuggingFace URL now. Verify `PIPER_VOICE` is a valid model name (like `en_US-lessac-medium`).

### "Audio is choppy"
*   **Cause**: CPU overloaded.
*   **Fix**: Change `WHISPER_MODEL` to `tiny` in `.env`.

### "Connection Refused"
*   **Cause**: Server is not running.
*   **Fix**: Ensure the terminal running `uvicorn` is open and active.
