import io
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response, JSONResponse
from dotenv import load_dotenv
import requests

# Free alternatives for STT and TTS
from faster_whisper import WhisperModel
import pyttsx3

# Load environment variables from .env file
load_dotenv()

# -------------------------
# Config
# -------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", "./data")).resolve()
SERVER_TOKEN = os.getenv("INTERFACE_API_TOKEN", "")
if not SERVER_TOKEN:
    raise RuntimeError("INTERFACE_API_TOKEN must be set on the server.")

# Whisper model configuration (offline)
WHISPER_MODEL_SIZE = "base"  # Options: tiny, base, small, medium, large-v2, large-v3
WHISPER_DEVICE = "cpu"  # Use "cuda" if you have NVIDIA GPU
WHISPER_COMPUTE_TYPE = "int8"  # Options: int8, float16, float32

# Ollama configuration (offline LLM)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")  # Can also use: mistral, phi, gemma, etc.

CONTEXT_TURNS = 8  # sent to LLM; full history still persisted

app = FastAPI(title="Voice Assistant Backend (Fully Offline)", version="0.3.0")

# Initialize Faster-Whisper model (offline STT)
print(f"[STARTUP] Loading Faster-Whisper model: {WHISPER_MODEL_SIZE}")
whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)
print("[STARTUP] Whisper model loaded successfully")

# Initialize pyttsx3 TTS engine (offline TTS)
print("[STARTUP] Initializing pyttsx3 TTS engine")
tts_engine = pyttsx3.init()
# Configure TTS settings
tts_engine.setProperty('rate', 175)  # Speed (words per minute)
tts_engine.setProperty('volume', 1.0)  # Volume (0.0 to 1.0)
print("[STARTUP] TTS engine initialized")

# Test Ollama connection
print(f"[STARTUP] Testing Ollama connection at {OLLAMA_BASE_URL}")
try:
    response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
    if response.status_code == 200:
        models = response.json().get("models", [])
        model_names = [m.get("name") for m in models]
        print(f"[STARTUP] Ollama connected! Available models: {model_names}")
        if OLLAMA_MODEL not in model_names and not any(OLLAMA_MODEL in m for m in model_names):
            print(f"[WARNING] Model '{OLLAMA_MODEL}' not found. Available: {model_names}")
            print(f"[WARNING] Run: ollama pull {OLLAMA_MODEL}")
    else:
        print(f"[WARNING] Ollama API returned status {response.status_code}")
except Exception as e:
    print(f"[ERROR] Could not connect to Ollama: {e}")
    print(f"[ERROR] Make sure Ollama is running: https://ollama.ai/")


# -------------------------
# Utilities: persistence layout
# -------------------------
def session_dir(session_id: str) -> Path:
    return DATA_DIR / "sessions" / session_id

def turn_dir(session_id: str, turn_id: str) -> Path:
    return session_dir(session_id) / "turns" / turn_id

def ensure_dirs(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def now_ms() -> int:
    return int(time.time() * 1000)


def require_auth(x_interface_api_token: Optional[str]) -> None:
    if not x_interface_api_token or x_interface_api_token != SERVER_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")


def read_wav_duration_ms(wav_bytes: bytes) -> int:
    try:
        with sf.SoundFile(io.BytesIO(wav_bytes)) as f:
            frames = len(f)
            sr = f.samplerate
        return int(frames / sr * 1000)
    except Exception:
        return -1


def load_recent_turns(session_id: str, limit: int) -> List[Dict[str, Any]]:
    """Load recent turns for context, newest last."""
    sdir = session_dir(session_id)
    troot = sdir / "turns"
    if not troot.exists():
        return []

    # turn IDs are strings; we store them as zero-padded like 0001-<uuid>
    turns = sorted([p for p in troot.iterdir() if p.is_dir()])
    turns = turns[-limit:]
    out: List[Dict[str, Any]] = []
    for t in turns:
        user_txt = (t / "transcript.json")
        assistant_txt = (t / "assistant.txt")
        if user_txt.exists():
            out.append({"role": "user", "content": json.loads(user_txt.read_text(encoding="utf-8")).get("text", "")})
        if assistant_txt.exists():
            out.append({"role": "assistant", "content": assistant_txt.read_text(encoding="utf-8")})
    return out


# -------------------------
# Tool calling (robotics-ready hook)
# -------------------------
# You can add tools later. Keeping the registry now avoids refactors.
TOOLS: List[Dict[str, Any]] = [
    # Example placeholder tool:
    # {
    #   "type": "function",
    #   "function": {
    #     "name": "ping_robot",
    #     "description": "Check if the robot is reachable.",
    #     "parameters": {"type": "object", "properties": {}, "required": []}
    #   }
    # }
]

def dispatch_tool(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    # Placeholder: wire to ROS2/TCP later.
    # Return JSON-serializable result.
    if name == "ping_robot":
        return {"ok": True, "message": "Robot bridge not configured yet."}
    return {"ok": False, "error": f"Unknown tool: {name}"}


# -------------------------
# Core LLM call (Ollama API)
# -------------------------
def run_llm(session_id: str, user_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Returns (assistant_text, tool_log)
    Uses Ollama for fully offline LLM inference
    """
    # Minimal system prompt; extend later
    system = (
        "You are a helpful desktop voice assistant. "
        "Be concise and conversational. Keep responses brief and to the point. "
        "If you don't know something, say so honestly."
    )

    history = load_recent_turns(session_id, CONTEXT_TURNS)

    # Build messages for Ollama
    messages = [{"role": "system", "content": system}] + history + [{"role": "user", "content": user_text}]

    tool_log: List[Dict[str, Any]] = []

    try:
        # Call Ollama API
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                }
            },
            timeout=60
        )

        if response.status_code == 200:
            result = response.json()
            assistant_text = result.get("message", {}).get("content", "")
        else:
            print(f"[ERROR] Ollama API error: {response.status_code} - {response.text}")
            assistant_text = "I'm having trouble thinking right now. Please try again."

    except requests.exceptions.Timeout:
        print("[ERROR] Ollama request timed out")
        assistant_text = "Sorry, I'm taking too long to respond. Please try again."
    except Exception as e:
        print(f"[ERROR] Ollama error: {e}")
        assistant_text = "I encountered an error. Please make sure Ollama is running."

    if not assistant_text:
        assistant_text = "I'm not sure I understood—can you rephrase that?"

    return assistant_text.strip(), tool_log


def run_stt(audio_bytes: bytes) -> str:
    """
    Free offline STT using Faster-Whisper
    """
    t0 = time.perf_counter()

    # Save audio to temporary file (Faster-Whisper works with files)
    temp_audio = io.BytesIO(audio_bytes)

    # Transcribe using Faster-Whisper
    segments, info = whisper_model.transcribe(temp_audio, beam_size=5)

    # Combine all segments into one transcript
    transcript_parts = []
    for segment in segments:
        transcript_parts.append(segment.text)

    text = " ".join(transcript_parts).strip()

    elapsed = time.perf_counter() - t0
    print(f"[STT] Transcription took {elapsed:.2f}s")

    return text


def run_tts(text: str) -> bytes:
    """
    Free offline TTS using pyttsx3
    Note: pyttsx3 can be flaky on some systems. If this hangs, consider using a different TTS engine.
    """
    # Generate unique temp file
    temp_file = Path(f"temp_tts_{uuid.uuid4().hex[:8]}.wav")

    try:
        # Create a fresh engine instance for this request to avoid threading issues
        import pyttsx3
        engine = pyttsx3.init()

        # Configure voice settings
        engine.setProperty('rate', 180)  # Speed of speech
        engine.setProperty('volume', 1.0)  # Volume (0.0 to 1.0)

        # Save speech to file
        engine.save_to_file(text, str(temp_file))
        engine.runAndWait()
        engine.stop()

        # Read the generated WAV file
        if temp_file.exists():
            audio_bytes = temp_file.read_bytes()
            return audio_bytes
        else:
            raise Exception("TTS failed to generate audio file")
    except Exception as e:
        print(f"[ERROR] TTS failed: {e}")
        # Return empty WAV file as fallback
        import wave
        import io
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b'')
        return buf.getvalue()
    finally:
        # Clean up temp file
        if temp_file.exists():
            try:
                temp_file.unlink()
            except:
                pass


# -------------------------
# API endpoints
# -------------------------
@app.get("/")
async def root():
    """Root endpoint - Health check"""
    return {
        "service": "Voice Assistant Backend (Fully Offline)",
        "version": "0.3.0",
        "status": "running",
        "features": {
            "stt": "Faster-Whisper (offline)",
            "tts": "pyttsx3 (offline)",
            "llm": f"Ollama {OLLAMA_MODEL} (offline)"
        },
        "cost": "100% FREE - No API costs!",
        "endpoints": {
            "docs": "/docs",
            "voice_turn": "/v1/voice-turn",
            "get_session": "/v1/sessions/{session_id}",
            "get_turn_audio": "/v1/sessions/{session_id}/turns/{turn_id}/assistant.wav"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    # Check Ollama connection
    ollama_status = False
    ollama_models = []
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        if response.status_code == 200:
            ollama_status = True
            models = response.json().get("models", [])
            ollama_models = [m.get("name") for m in models]
    except:
        pass

    return {
        "status": "healthy",
        "server_token_configured": bool(SERVER_TOKEN),
        "whisper_model_loaded": whisper_model is not None,
        "tts_engine_initialized": tts_engine is not None,
        "ollama_connected": ollama_status,
        "ollama_url": OLLAMA_BASE_URL,
        "ollama_model": OLLAMA_MODEL,
        "ollama_available_models": ollama_models
    }

@app.post("/v1/voice-turn")
async def voice_turn(
    session_id: str = Form(...),
    audio_file: UploadFile = File(...),
    x_interface_api_token: Optional[str] = Header(default=None),
):
    require_auth(x_interface_api_token)

    try:
        # Read upload
        print(f"[INFO] Received request for session: {session_id}")
        wav_bytes = await audio_file.read()
        if not wav_bytes:
            raise HTTPException(status_code=400, detail="Empty audio upload")
        print(f"[INFO] Audio received: {len(wav_bytes)} bytes")

        ensure_dirs(DATA_DIR)
        ensure_dirs(session_dir(session_id))

        # Create a stable, sortable turn_id
        turn_id = f"{now_ms()}-{uuid.uuid4().hex[:8]}"
        tdir = turn_dir(session_id, turn_id)
        ensure_dirs(tdir)

        # Save user audio
        (tdir / "user.wav").write_bytes(wav_bytes)

        # Metrics
        timings: Dict[str, Any] = {}
        timings["recorded_audio_ms_est"] = read_wav_duration_ms(wav_bytes)

        # STT (Free Offline)
        print("[INFO] Starting STT (Faster-Whisper)...")
        stt_t0 = time.perf_counter()
        transcript_text = run_stt(wav_bytes)
        timings["stt_ms"] = int((time.perf_counter() - stt_t0) * 1000)
        print(f"[INFO] STT completed: '{transcript_text}'")

        (tdir / "transcript.json").write_text(json.dumps({"text": transcript_text}, ensure_ascii=False, indent=2), encoding="utf-8")

        # LLM (Ollama - Offline)
        print("[INFO] Starting LLM (Ollama)...")
        llm_t0 = time.perf_counter()
        assistant_text, tool_log = run_llm(session_id, transcript_text)
        timings["llm_ms"] = int((time.perf_counter() - llm_t0) * 1000)
        print(f"[INFO] LLM completed: '{assistant_text}'")

        (tdir / "assistant.txt").write_text(assistant_text, encoding="utf-8")
        (tdir / "tools.json").write_text(json.dumps(tool_log, ensure_ascii=False, indent=2), encoding="utf-8")

        # TTS (Free Offline)
        print("[INFO] Starting TTS (pyttsx3)...")
        tts_t0 = time.perf_counter()
        assistant_wav = run_tts(assistant_text)
        timings["tts_ms"] = int((time.perf_counter() - tts_t0) * 1000)
        print(f"[INFO] TTS completed: {len(assistant_wav)} bytes")

        (tdir / "assistant.wav").write_bytes(assistant_wav)

        timings["total_ms_est"] = timings.get("stt_ms", 0) + timings.get("llm_ms", 0) + timings.get("tts_ms", 0)
        (tdir / "timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")

        print(f"[INFO] Request completed successfully")
        # Return JSON + audio as base64? For WAV, better to fetch audio separately (keeps JSON light).
        return JSONResponse(
            {
                "session_id": session_id,
                "turn_id": turn_id,
                "transcript": transcript_text,
                "assistant_text": assistant_text,
                "timings": timings,
                "audio_url": f"/v1/sessions/{session_id}/turns/{turn_id}/assistant.wav",
            }
        )
    except Exception as e:
        print(f"[ERROR] Exception in voice_turn: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {type(e).__name__}: {str(e)}")

@app.post("/v1/voice-input")
async def voice_input(
    session_id: str = Form(...),
    audio_file: UploadFile = File(...),
    x_interface_api_token: Optional[str] = Header(default=None),
):
    """Voice input with text output - does STT and LLM, but skips TTS"""
    require_auth(x_interface_api_token)

    try:
        # Read upload
        print(f"[INFO] Voice input request for session: {session_id}")
        wav_bytes = await audio_file.read()
        if not wav_bytes:
            raise HTTPException(status_code=400, detail="Empty audio upload")
        print(f"[INFO] Audio received: {len(wav_bytes)} bytes")

        ensure_dirs(DATA_DIR)
        ensure_dirs(session_dir(session_id))

        # Create a stable, sortable turn_id
        turn_id = f"{now_ms()}-{uuid.uuid4().hex[:8]}"
        tdir = turn_dir(session_id, turn_id)
        ensure_dirs(tdir)

        # Save user audio
        (tdir / "user.wav").write_bytes(wav_bytes)

        # Metrics
        timings: Dict[str, Any] = {}
        timings["recorded_audio_ms_est"] = read_wav_duration_ms(wav_bytes)

        # STT (Free Offline)
        print("[INFO] Starting STT (Faster-Whisper)...")
        stt_t0 = time.perf_counter()
        transcript_text = run_stt(wav_bytes)
        timings["stt_ms"] = int((time.perf_counter() - stt_t0) * 1000)
        print(f"[INFO] STT completed: '{transcript_text}'")

        (tdir / "transcript.json").write_text(json.dumps({"text": transcript_text}, ensure_ascii=False, indent=2), encoding="utf-8")

        # LLM (Ollama - Offline)
        print("[INFO] Starting LLM (Ollama)...")
        llm_t0 = time.perf_counter()
        assistant_text, tool_log = run_llm(session_id, transcript_text)
        timings["llm_ms"] = int((time.perf_counter() - llm_t0) * 1000)
        print(f"[INFO] LLM completed: '{assistant_text}'")

        (tdir / "assistant.txt").write_text(assistant_text, encoding="utf-8")
        (tdir / "tools.json").write_text(json.dumps(tool_log, ensure_ascii=False, indent=2), encoding="utf-8")

        # Skip TTS - just return text
        timings["total_ms_est"] = timings.get("stt_ms", 0) + timings.get("llm_ms", 0)
        (tdir / "timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")

        print(f"[INFO] Voice input request completed successfully")

        return JSONResponse(
            {
                "session_id": session_id,
                "turn_id": turn_id,
                "transcript": transcript_text,
                "assistant_text": assistant_text,
                "timings": timings,
                "mode": "voice_input_only"
            }
        )
    except Exception as e:
        print(f"[ERROR] Exception in voice_input: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {type(e).__name__}: {str(e)}")

@app.post("/v1/text-chat")
async def text_chat(
    data: Dict[str, str],
    x_interface_api_token: Optional[str] = Header(default=None),
):
    """Text-only endpoint - skips STT and TTS for faster response"""
    require_auth(x_interface_api_token)
    session_id = data.get("session_id")
    user_text = data.get("user_text")
    
    if not session_id or not user_text:
        raise HTTPException(status_code=400, detail="Missing session_id or user_text")

    try:
        print(f"[INFO] Text chat request for session: {session_id}")
        print(f"[INFO] User text: '{user_text}'")

        ensure_dirs(DATA_DIR)
        ensure_dirs(session_dir(session_id))

        # Create a stable, sortable turn_id
        turn_id = f"{now_ms()}-{uuid.uuid4().hex[:8]}"
        tdir = turn_dir(session_id, turn_id)
        ensure_dirs(tdir)

        # Save user text
        (tdir / "transcript.json").write_text(
            json.dumps({"text": user_text}, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        # Metrics
        timings: Dict[str, Any] = {}

        # LLM only (no STT, no TTS)
        print("[INFO] Starting LLM (Ollama)...")
        llm_t0 = time.perf_counter()
        assistant_text, tool_log = run_llm(session_id, user_text)
        timings["llm_ms"] = int((time.perf_counter() - llm_t0) * 1000)
        print(f"[INFO] LLM completed: '{assistant_text}'")

        (tdir / "assistant.txt").write_text(assistant_text, encoding="utf-8")
        (tdir / "tools.json").write_text(json.dumps(tool_log, ensure_ascii=False, indent=2), encoding="utf-8")

        timings["total_ms_est"] = timings.get("llm_ms", 0)
        (tdir / "timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")

        print(f"[INFO] Text chat completed successfully")

        return JSONResponse(
            {
                "session_id": session_id,
                "turn_id": turn_id,
                "transcript": user_text,
                "assistant_text": assistant_text,
                "timings": timings,
                "mode": "text_only"
            }
        )
    except Exception as e:
        print(f"[ERROR] Exception in text_chat: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {type(e).__name__}: {str(e)}")

@app.get("/v1/sessions/{session_id}")
def get_session(session_id: str, x_interface_api_token: Optional[str] = Header(default=None)):
    require_auth(x_interface_api_token)
    sdir = session_dir(session_id)
    troot = sdir / "turns"
    if not troot.exists():
        return {"session_id": session_id, "turns": []}
    turns = sorted([p.name for p in troot.iterdir() if p.is_dir()])
    return {"session_id": session_id, "turns": turns}

@app.get("/v1/sessions/{session_id}/turns/{turn_id}/assistant.wav")
def get_turn_audio(session_id: str, turn_id: str, x_interface_api_token: Optional[str] = Header(default=None)):
    require_auth(x_interface_api_token)
    path = turn_dir(session_id, turn_id) / "assistant.wav"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Audio not found")
    return Response(content=path.read_bytes(), media_type="audio/wav")
