# 🛡️ Offline Interactive AI Server

This backend runs **100% locally** on your machine. No data leaves your computer.

## 🏗️ Architecture

```
🎤 User Audio (Client)
      ⬇️
[FastAPI Server] (Port 8000)
      ⬇️
1. 👂 STT: Faster Whisper (Local)
   * Converts speech to text.
      ⬇️
2. 🧠 LLM: Ollama (Local)
   * Runs Llama 3, Mistral, or Phi locally.
      ⬇️
3. 🗣️ TTS: pyttsx3 (Local)
   * Basic offline text-to-speech engine.
      ⬇️
🔊 Audio Response (Client)
```

## 📦 Software Used
*   **Ollama**: Runs large language models locally.
*   **Faster-Whisper**: Local speech recognition.
*   **pyttsx3**: Offline text-to-speech library (uses OS voices).

## 🚀 Setup & Execution

### 1. Prerequisites (Ollama)
1.  Download **[Ollama](https://ollama.ai/)**.
2.  Pull a model (run this in any terminal):
    ```bash
    ollama pull llama3.2
    # OR for lower memory:
    ollama pull llama2-uncensored
    ```

### 2. Install Dependencies
Open a terminal in this folder:
```bash
cd offline_server
pip install -r requirements.txt
```

### 3. Run the Server
```bash
# Make sure you are inside the offline_server directory
python -m uvicorn server:app --reload --host 0.0.0.0 --port 8000
```
*The server will verify Ollama connectivity on startup.*

## 🔧 Troubleshooting

### "Could not connect to Ollama"
*   **Cause**: Ollama app is not running.
*   **Fix**: Launch the Ollama application on your computer. It must be running in the background.

### "Model not found"
*   **Cause**: You requested `llama3.2` but haven't pulled it.
*   **Fix**: Run `ollama pull llama3.2` in your terminal.

### "Response is slow"
*   **Cause**: Your computer hardware limits.
*   **Fix**: Use a smaller LLM (like `phi` or `tinyllama`) or a `tiny` Whisper model.

### "Robotic Voice"
*   **Cause**: `pyttsx3` uses your system's default TTS.
*   **Fix**: Configure your OS (Windows/Mac) default voice in system settings.
