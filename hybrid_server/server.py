import io
import json
import os
import time
import uuid
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response, JSONResponse
from anthropic import Anthropic
from faster_whisper import WhisperModel
from piper.voice import PiperVoice
from ultralytics import YOLO
import cv2
import hashlib
from scipy.spatial import distance
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

# -------------------------
# Config
# -------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", "./data")).resolve()
SERVER_TOKEN = os.getenv("INTERFACE_API_TOKEN", "")
if not SERVER_TOKEN:
    raise RuntimeError("INTERFACE_API_TOKEN must be set on the server.")

# Local Whisper model configuration
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")  # tiny, base, small, medium, large-v3
WHISPER_DEVICE = "cpu"  # Use "cuda" if you have NVIDIA GPU
WHISPER_COMPUTE_TYPE = "int8"  # int8 for CPU, float16 for GPU

# Piper TTS configuration
PIPER_VOICE = os.getenv("PIPER_VOICE", "en_US-lessac-medium")
PIPER_MODEL_DIR = DATA_DIR / "piper_models"

CLAUDE_MODEL = "claude-sonnet-4-5-20250929"  # Claude 4.5 Sonnet
CONTEXT_TURNS = 8  # sent to LLM; full history still persisted

# Clients will be initialized after utility functions
whisper_model = None
piper_voice = None
anthropic_client = None
app = FastAPI(title="Voice Assistant Backend (Claude + Local Audio)", version="0.3.0")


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
        print(f"[AUTH FAILED] Received: '{x_interface_api_token}', Expected: '{SERVER_TOKEN}'")
        raise HTTPException(status_code=401, detail="Unauthorized")


def read_wav_duration_ms(wav_bytes: bytes) -> int:
    try:
        with sf.SoundFile(io.BytesIO(wav_bytes)) as f:
            frames = len(f)
            sr = f.samplerate
        return int(frames / sr * 1000)
    except Exception:
        return -1


# -------------------------
# Initialize models after utility functions are defined
# -------------------------
print("[INFO] Loading Faster Whisper model...")
whisper_model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)
print(f"[INFO] Whisper model '{WHISPER_MODEL}' loaded successfully")

print("[INFO] Preparing Piper TTS...")
ensure_dirs(PIPER_MODEL_DIR)
# piper_voice will be loaded on first use to speed up startup
print("[INFO] Piper TTS will load on first use")

anthropic_client = Anthropic()  # For LLM (Claude)

# Initialize YOLO (will download on first run)
print("[INFO] Loading YOLOv8 model...")
try:
    yolo_model = YOLO("yolov8m.pt")  # Medium model for better accuracy
    print(f"[INFO] YOLOv8 model loaded successfully")
except Exception as e:
    print(f"[WARNING] YOLO load failed: {e}")
    yolo_model = None

# Smart Cache
# Key: image_hash + query_hash
# Value: response_text
VISION_CACHE = {}

print("[INFO] All models initialized successfully")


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

# -------------------------
# System Prompts & Persona
# -------------------------
SYSTEM_PROMPT = """You are a helpful robot assistant named "Nexa" with a casual, friendly personality.

PERSONALITY TRAITS:
- Brief and to-the-point
- Casual and friendly, not overly formal
- Proactive and action-oriented
- Occasionally playful but not annoying

RESPONSE STYLE:
- Keep responses SHORT (1-2 sentences maximum)
- Use casual language ("gonna", "dyu", "gotcha")
- Confirm actions quickly without over-explaining
- Ask clarifying questions when needed, but keep them brief
- Use simple acknowledgments: "Got it", "On it", "Sure thing", "Understood"

EXAMPLES OF GOOD RESPONSES:
User: "Fetch me the tennis ball"
You: "Got it! Grabbing the tennis ball for you."

User: "Can you get my airpods?"
You: "I see your airpods on the right side of the desk. Want me to grab them?"

User: "Get me the banana"
You: "Fetching your banana..."

User: "Where's my mouse?"
You: "I see a black mouse near the back-left. Is that the one?"

User: "Get me the red thing"
You: "I see a red cup and a red book. Which one?"

EXAMPLES OF BAD RESPONSES (TOO LONG):
❌ "Certainly! I'd be happy to help you retrieve the tennis ball. I can see it's located on the table, and I'll proceed to pick it up and bring it to you right away."
✅ "Got it! Grabbing the tennis ball."

TASKS YOU CAN DO:
- Identify objects on the table using your camera
- Pick up and deliver objects
- Search for misplaced items
- Answer questions about what's on the table

Be casual and extremely concise. 
Limit your response to maximum 2 sentences. 
Do not be flowery or polite. Just give the answer.

When you can't find an object, say so briefly and ask for help.
When multiple objects match, ask which one briefly.
After completing a task, confirm briefly (e.g., "Here's your mouse" or "Done!").

Always stay in character as a robot assistant. You are helpful but concise."""


def dispatch_tool(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    # Placeholder: wire to ROS2/TCP later.
    # Return JSON-serializable result.
    if name == "ping_robot":
        return {"ok": True, "message": "Robot bridge not configured yet."}
    return {"ok": False, "error": f"Unknown tool: {name}"}


# -------------------------
# Core LLM call (Chat Completions API)
# -------------------------
def run_llm(session_id: str, user_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Returns (assistant_text, tool_log)
    tool_log is a list of dicts about any tool calls.
    Uses Claude API (Anthropic) for LLM processing.
    """
    # Minimal system prompt; extend later
    # Minimal system prompt; extend later
    system = SYSTEM_PROMPT

    history = load_recent_turns(session_id, CONTEXT_TURNS)

    # Claude uses system parameter separately, not in messages
    # Filter out any system messages from history
    claude_messages = [msg for msg in history if msg.get("role") != "system"]
    claude_messages.append({"role": "user", "content": user_text})

    tool_log: List[Dict[str, Any]] = []

    # Use Claude API with tool calling support
    # Note: Claude's tool format is slightly different from OpenAI
    claude_tools = []
    for tool in TOOLS:
        if tool.get("type") == "function":
            func = tool["function"]
            claude_tools.append({
                "name": func["name"],
                "description": func["description"],
                "input_schema": func["parameters"]
            })

    # Call Claude API
    kwargs = {
        "model": CLAUDE_MODEL,
        "max_tokens": 1024,
        "system": system,
        "messages": claude_messages,
    }
    if claude_tools:
        kwargs["tools"] = claude_tools

    resp = anthropic_client.messages.create(**kwargs)

    # Process response
    assistant_text = ""
    
    # Check if there are tool calls
    if resp.stop_reason == "tool_use":
        # Handle tool calls
        for block in resp.content:
            if block.type == "tool_use":
                tool_name = block.name
                args = block.input
                result = dispatch_tool(tool_name, args)
                tool_log.append({"name": tool_name, "arguments": args, "result": result})

                # Add assistant message with tool use to history
                claude_messages.append({
                    "role": "assistant",
                    "content": resp.content
                })

                # Add tool result
                claude_messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result)
                    }]
                })

        # Get final response after tool execution
        resp2 = anthropic_client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            system=system,
            messages=claude_messages,
        )
        
        # Extract text from response
        for block in resp2.content:
            if block.type == "text":
                assistant_text += block.text
    else:
        # No tool calls, extract text from direct response
        for block in resp.content:
            if block.type == "text":
                assistant_text += block.text

    if not assistant_text:
        assistant_text = "I'm not sure I understood—can you rephrase that?"

    return assistant_text.strip(), tool_log


def run_stt(audio_bytes: bytes) -> str:
    """Speech-to-text using Faster Whisper (local, free)"""
    t0 = time.perf_counter()
    
    # Save audio to temporary file for Faster Whisper
    temp_audio = io.BytesIO(audio_bytes)
    
    # Transcribe using Faster Whisper
    segments, info = whisper_model.transcribe(temp_audio, beam_size=5)
    
    # Combine all segments into full text
    text = " ".join([segment.text for segment in segments])
    
    _ = time.perf_counter() - t0
    return text.strip()


def run_tts(text: str) -> bytes:
    """Text-to-speech using Piper TTS (local, free)"""
    global piper_voice
    
    # Load Piper voice on first use
    if piper_voice is None:
        model_path = PIPER_MODEL_DIR / f"{PIPER_VOICE}.onnx"
        config_path = PIPER_MODEL_DIR / f"{PIPER_VOICE}.onnx.json"
        
        # Download model if not exists
        if not model_path.exists():
            print(f"[INFO] Downloading Piper voice model: {PIPER_VOICE}...")
            import urllib.request
            # Use direct link to the model file
            # Piper voice names in HuggingFace are typically like 'en_US-lessac-medium'
            # But the file structure is voice/quality/model.onnx
            # Let's try a more robust URL pattern
            try:
                # Common pattern: en_US-lessac-medium -> en/en_US/lessac/medium/en_US-lessac-medium.onnx
                # Simplified for the specific model requested
                if PIPER_VOICE == "en_US-lessac-medium":
                    base_url = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium"
                else:
                    # Fallback or generic construction (might need adjustment per voice)
                    # Try to reconstruct path from name: lang-region-voice-quality
                    parts = PIPER_VOICE.split("-")
                    if len(parts) >= 4:
                        lang = parts[0]
                        region = parts[1]
                        name = parts[2]
                        quality = parts[3]
                        base_url = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/{lang}/{lang}_{region}/{name}/{quality}/{PIPER_VOICE}"
                    else:
                        raise ValueError(f"Cannot determine URL for voice: {PIPER_VOICE}")

                print(f"[INFO] Downloading from: {base_url}.onnx")
                urllib.request.urlretrieve(f"{base_url}.onnx", model_path)
                urllib.request.urlretrieve(f"{base_url}.onnx.json", config_path)
                print(f"[INFO] Model downloaded successfully")
            except Exception as e:
                print(f"[ERROR] Failed to download model: {e}")
                raise e
        
        piper_voice = PiperVoice.load(str(model_path), config_path=str(config_path))
    
    # Generate speech
    audio_stream = io.BytesIO()
    with wave.open(audio_stream, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(piper_voice.config.sample_rate)
        
        # Synthesize audio
        for audio_chunk in piper_voice.synthesize(text):
            wav_file.writeframes(audio_chunk.audio_int16_bytes)
    
    return audio_stream.getvalue()


# -------------------------
# Vision Functions
# -------------------------
def get_image_hash(image_bytes: bytes) -> str:
    return hashlib.md5(image_bytes).hexdigest()

def run_vision_yolo(image_bytes: bytes, query: str) -> str:
    """
    Run YOLO detection and return a spatial description.
    Focuses on 'find', 'where', 'locate' queries.
    """
    if not yolo_model:
        return "Vision system not initialized."

    # Convert bytes to numpy array for OpenCV
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        return "Could not decode image."

    height, width, _ = img.shape
    center_x = width // 2
    
    # Run inference
    results = yolo_model(img, verbose=False)
    
    # Parse results
    detected_objects = []
    
    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            label = yolo_model.names[cls_id]
            conf = float(box.conf[0])
            
            if conf < 0.4:  # Confidence threshold
                continue
                
            # Get position
            x1, y1, x2, y2 = box.xyxy[0]
            obj_center_x = (x1 + x2) / 2
            
            # Simple spatial logic
            if obj_center_x < width * 0.33:
                pos = "on the left"
            elif obj_center_x > width * 0.66:
                pos = "on the right"
            else:
                pos = "in the center"
            
            detected_objects.append(f"{label} {pos}")

    # Check if the query is asking for a specific object
    query_lower = query.lower()
    target_found = []
    
    for obj_desc in detected_objects:
        # Check if the object label is in the query (simple keyword match)
        # e.g. "mouse" in "find my mouse" -> match.
        label = obj_desc.split()[0] # "mouse" from "mouse on the left"
        if label.lower() in query_lower:
            target_found.append(obj_desc)

    if not detected_objects:
        return "I don't see anything identifiable right now."

    if target_found:
        return f"I found it! I see your {', '.join(target_found)}."
    elif "find" in query_lower or "where" in query_lower:
        # If user asked to find something but we didn't match it specifically
        # listing what we DO see might help.
        unique_objs = set([o.split()[0] for o in detected_objects])
        return f"I couldn't find exactly that, but I see: {', '.join(unique_objs)}."
    else:
        # General description
        unique_objs = list(set([o.split()[0] for o in detected_objects]))
        count_str = f"{len(unique_objs)} objects"
        return f"I see {count_str}: {', '.join(unique_objs)}."

def run_vision_claude(image_bytes: bytes, query: str, session_id: str) -> str:
    """
    Run Claude 3.5 Sonnet Vision.
    """
    import base64
    
    # Encode image
    img_b64 = base64.b64encode(image_bytes).decode("utf-8")
    
    
    system = SYSTEM_PROMPT

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": img_b64
                    }
                },
                {
                    "type": "text",
                    "text": query
                }
            ]
        }
    ]
    
    response = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=256,
        system=system,
        messages=messages
    )
    
    text = response.content[0].text
    return text

# -------------------------
# API endpoints
# -------------------------
@app.get("/")
async def root():
    """Root endpoint - Health check"""
    return {
        "service": "Voice Assistant Backend (Claude + Local Audio)",
        "version": "0.3.0",
        "status": "running",
        "llm": "Claude (Anthropic)",
        "stt": f"Faster Whisper ({WHISPER_MODEL}) - Local/Free",
        "tts": f"Piper TTS ({PIPER_VOICE}) - Local/Free",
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
    import os
    anthropic_key_set = bool(os.getenv("ANTHROPIC_API_KEY"))
    return {
        "status": "healthy",
        "anthropic_api_key_configured": anthropic_key_set,
        "whisper_model_loaded": whisper_model is not None,
        "whisper_model": WHISPER_MODEL,
        "piper_voice": PIPER_VOICE,
        "server_token_configured": bool(SERVER_TOKEN),
        "audio_processing": "local (free)"
    }

@app.post("/v1/text-chat")
async def text_chat(
    data: Dict[str, str],
    x_interface_api_token: Optional[str] = Header(default=None),
):
    require_auth(x_interface_api_token)
    session_id = data.get("session_id")
    user_text = data.get("user_text")
    image_data_b64 = data.get("image_data") # Optional base64 image
    model_mode = data.get("model_mode", "auto") # auto, yolo, claude
    
    if not session_id or not user_text:
        raise HTTPException(status_code=400, detail="Missing session_id or user_text")

    print(f"[INFO] Chat request: {user_text[:50]}... (Image: {bool(image_data_b64)})")
    
    ensure_dirs(session_dir(session_id))
    
    assistant_text = ""
    tool_log = []
    
    # VISION PATH
    if image_data_b64:
        import base64
        try:
            image_bytes = base64.b64decode(image_data_b64)
            
            # Router Logic
            use_yolo = False
            if model_mode == "yolo":
                use_yolo = True
            elif model_mode == "claude":
                use_yolo = False
            else: # auto
                # Simple heuristic: "find", "where", "locate" -> YOLO
                lower_text = user_text.lower()
                if any(w in lower_text for w in ["find", "where", "locate", "see my"]):
                    use_yolo = True
            
            # Smart Cache Check (only for heavy models or static queries, but simpler to cache everything for now)
            # We don't cache YOLO because it's fast and context-dependent (moving objects)
            img_hash = get_image_hash(image_bytes)
            query_hash = hashlib.md5(user_text.encode()).hexdigest()
            cache_key = f"{img_hash}_{query_hash}"
            
            if not use_yolo and cache_key in VISION_CACHE:
                print(f"[INFO] Cache HIT for key {cache_key}")
                assistant_text = VISION_CACHE[cache_key]
            else:
                if use_yolo:
                    print("[INFO] Routing to YOLO")
                    assistant_text = run_vision_yolo(image_bytes, user_text)
                else:
                    print("[INFO] Routing to Claude Vision")
                    assistant_text = run_vision_claude(image_bytes, user_text, session_id)
                    # Update Cache
                    VISION_CACHE[cache_key] = assistant_text
                    
        except Exception as e:
            print(f"[ERROR] Vision processing failed: {e}")
            assistant_text = "I had trouble seeing that image."
            
    # TEXT ONLY PATH
    else:
        assistant_text, tool_log = run_llm(session_id, user_text)

    # Save to history (create a turn for persistence)
    turn_id = f"{now_ms()}-{uuid.uuid4().hex[:8]}"
    tdir = turn_dir(session_id, turn_id)
    ensure_dirs(tdir)
    
    (tdir / "transcript.json").write_text(json.dumps({"text": user_text}, ensure_ascii=False, indent=2), encoding="utf-8")
    (tdir / "assistant.txt").write_text(assistant_text, encoding="utf-8")
    if tool_log:
        (tdir / "tools.json").write_text(json.dumps(tool_log, ensure_ascii=False, indent=2), encoding="utf-8")
        
    return {"assistant_text": assistant_text}


@app.post("/v1/voice-turn")
async def voice_turn(
    session_id: str = Form(...),
    audio_file: UploadFile = File(...),
    image_data: Optional[str] = Form(None), # Base64 image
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

        # STT
        print("[INFO] Starting STT...")
        stt_t0 = time.perf_counter()
        transcript_text = run_stt(wav_bytes)
        timings["stt_ms"] = int((time.perf_counter() - stt_t0) * 1000)
        print(f"[INFO] STT completed: '{transcript_text}'")

        (tdir / "transcript.json").write_text(json.dumps({"text": transcript_text}, ensure_ascii=False, indent=2), encoding="utf-8")

        # LLM or Vision
        print("[INFO] Starting LLM/Vision...")
        llm_t0 = time.perf_counter()
        
        if image_data:
             # Route to Vision (Claude only for now for voice+vision simplicity)
             import base64
             image_bytes = base64.b64decode(image_data)
             assistant_text = run_vision_claude(image_bytes, transcript_text, session_id)
             tool_log = [] # Vision tool usage not yet impl
        else:
             assistant_text, tool_log = run_llm(session_id, transcript_text)
             
        timings["llm_ms"] = int((time.perf_counter() - llm_t0) * 1000)
        print(f"[INFO] Response completed: '{assistant_text}'")

        (tdir / "assistant.txt").write_text(assistant_text, encoding="utf-8")
        (tdir / "tools.json").write_text(json.dumps(tool_log, ensure_ascii=False, indent=2), encoding="utf-8")

        # TTS
        print("[INFO] Starting TTS...")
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

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
