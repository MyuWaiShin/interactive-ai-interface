# 🎙️ Modular Interactive AI Interface

A professional, dual-mode voice assistant that lets you choose between **intelligence** (Claude 4.5) and **privacy** (Fully Local).

## 🌟 Overview

This project provides a single desktop interface (`apps/`) that works with two interchangeable backends:

1.  **Hybrid Server** (`hybrid_server/`): **Recommended**.
    *   **Logic**: Anthropic Claude 4.5 Sonnet (Best-in-class intelligence).
    *   **Audio**: Local Faster Whisper + Piper TTS (Free, private, fast).
    *   **Cost**: Low (~$0.10/day).
    *   **Best For**: Complex tasks, coding assistance, natural conversation.

2.  **Offline Server** (`offline_server/`): **Privacy Focused**.
    *   **Logic**: Ollama (Llama 2, Mistral, etc.).
    *   **Audio**: Local Faster Whisper + pyttsx3.
    *   **Cost**: Free (Runs on your hardware).
    *   **Best For**: Privacy, offline use, simple commands.

## � Project Structure

```bash
voice-assistant/
├── apps/                 # 🖥️ The Client
│   └── desktop_app_v2.py #    The modern PyQt6 GUI application.
│
├── hybrid_server/        # 🧠 The Hybrid Backend
│   ├── server.py         #    FastAPI server (Claude + Piper).
│   └── .env              #    API keys and config.
│
├── offline_server/       # 🛡️ The Offline Backend
│   ├── server.py         #    FastAPI server (Ollama + pyttsx3).
│   └── requirements.txt  #    Offline-specific deps.
│
└── README.md             #    This file.
```

## �️ Global Prerequisites

Before running either version, you need:
*   **Python 3.10+** installed.
*   **Git** (to clone/push).

## 🚀 Quick Start Guide

### Step 1: Initialize the Project
If you just cloned this, install the base dependencies for the client:
```bash
pip install PyQt6 requests sounddevice soundfile numpy
```

### Step 2: Choose Your Engine

*   **Option A: Hybrid (Smartest)**
    👉 **[Go to Hybrid Setup Guide](hybrid_server/README.md)**
    *   *Requires an Anthropic API Key.*

*   **Option B: Offline (Private)**
    👉 **[Go to Offline Setup Guide](offline_server/README.md)**
    *   *Requires Ollama installed.*

### Step 3: Verify Setup (Optional)
Run the included test script to check if your API keys and local models are working (for Hybrid mode):
```bash
python test_api_setup.py
```

### Step 4: Run the Desktop Client
Once your chosen server is running (on port 8000), launch the interface:

```bash
# From the root directory:
python apps/desktop_app_v2.py
```

## 📄 License
MIT License
