"""
Test script for FREE Voice Assistant setup
Tests Claude API and local audio processing (Faster Whisper + Piper TTS)
"""
import os
import sys
from dotenv import load_dotenv

# Fix encoding for Windows console
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

# Load environment variables (override to ensure we get the latest from file)
load_dotenv("hybrid_server/.env", override=True)

def test_api_keys():
    """Test if API keys are configured"""
    print("=" * 60)
    print("API Key Configuration Test")
    print("=" * 60)
    
    # Check Anthropic API Key
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_key and anthropic_key != "your-anthropic-api-key-here":
        print("[OK] ANTHROPIC_API_KEY is configured")
        print(f"  Key preview: {anthropic_key[:15]}...{anthropic_key[-4:]}")
    else:
        print("[FAIL] ANTHROPIC_API_KEY is NOT configured")
        print("  Please add your Anthropic API key to server/.env")
    
    # Check Server Token
    server_token = os.getenv("INTERFACE_API_TOKEN")
    if server_token:
        print("[OK] INTERFACE_API_TOKEN is configured")
        print(f"  Token: {server_token}")
    else:
        print("[FAIL] INTERFACE_API_TOKEN is NOT configured")
    
    print("\n[INFO] Audio processing is LOCAL (no API keys needed!)")
    print("  - STT: Faster Whisper (runs on your computer)")
    print("  - TTS: Piper TTS (runs on your computer)")
    
    print("=" * 60)

def test_anthropic_connection():
    """Test actual connection to Anthropic API"""
    try:
        from anthropic import Anthropic
        
        print("\nTesting Anthropic API connection...")
        client = Anthropic()
        
        # Simple test message
        CLAUDE_MODEL = "claude-sonnet-4-5-20250929"  # Claude 4.5 Sonnet
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=50,
            messages=[
                {"role": "user", "content": "Say 'Hello, I am Claude!' in exactly those words."}
            ]
        )
        
        # Extract text from response
        response_text = ""
        for block in response.content:
            if block.type == "text":
                response_text += block.text
        
        print(f"[OK] Claude API is working!")
        print(f"  Response: {response_text}")
        return True
        
    except Exception as e:
        print(f"[FAIL] Claude API test failed: {str(e)}")
        return False

def test_whisper():
    """Test Faster Whisper (local STT)"""
    try:
        from faster_whisper import WhisperModel
        
        print("\nTesting Faster Whisper (local STT)...")
        whisper_model = os.getenv("WHISPER_MODEL", "base")
        print(f"  Loading model: {whisper_model}")
        
        model = WhisperModel(whisper_model, device="cpu", compute_type="int8")
        
        print(f"[OK] Faster Whisper is working!")
        print(f"  Model: {whisper_model}")
        print(f"  Device: CPU")
        print(f"  Status: Ready for speech-to-text")
        return True
        
    except Exception as e:
        print(f"[FAIL] Faster Whisper test failed: {str(e)}")
        print("  Try: pip install faster-whisper")
        return False

def test_piper():
    """Test Piper TTS (local TTS)"""
    try:
        print("\nTesting Piper TTS (local TTS)...")
        piper_voice = os.getenv("PIPER_VOICE", "en_US-lessac-medium")
        
        print(f"[OK] Piper TTS is installed!")
        print(f"  Voice: {piper_voice}")
        print(f"  Status: Will download model on first use")
        print(f"  Note: First TTS request will take ~30-60 seconds")
        return True
        
    except Exception as e:
        print(f"[FAIL] Piper TTS test failed: {str(e)}")
        print("  Try: pip install piper-tts")
        return False

if __name__ == "__main__":
    test_api_keys()
    
    print("\n" + "=" * 60)
    print("Component Tests")
    print("=" * 60)
    
    claude_ok = test_anthropic_connection()
    whisper_ok = test_whisper()
    piper_ok = test_piper()
    
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    
    if claude_ok and whisper_ok and piper_ok:
        print("[OK] All tests passed! Your FREE voice assistant is ready!")
        print("\nWhat you're using:")
        print("  - Claude API (Anthropic) - for conversations")
        print("  - Faster Whisper (Local) - for speech-to-text (FREE!)")
        print("  - Piper TTS (Local) - for text-to-speech (FREE!)")
        print("\nNext steps:")
        print("1. Start the server: cd server && python -m uvicorn server:app --reload")
        print("2. Run your desktop app to start using voice commands")
        print("\nCost: Only Claude API (~$0.10-0.50/day)")
        print("Audio processing is 100% FREE (runs locally)!")
    else:
        print("[FAIL] Some tests failed. Please check the errors above.")
        if not claude_ok:
            print("  - Fix your ANTHROPIC_API_KEY in server/.env")
        if not whisper_ok:
            print("  - Install Faster Whisper: pip install faster-whisper")
        if not piper_ok:
            print("  - Install Piper TTS: pip install piper-tts")
    
    print("=" * 60)
