# SHWAN

**A local-first personal AI assistant focused on privacy, security, and user control.**

SHWAN is a personal AI assistant currently under development. The goal is to build an intelligent assistant that can understand context, remember useful information, and eventually perform controlled actions on the user's device.

The project prioritizes local processing, encrypted personal memory, controlled tool access, and explicit user authorization.

## Vision

The long-term vision is to create an assistant that can:

- Understand natural-language requests.
- Maintain useful long-term personal memory.
- Retrieve relevant information from previous interactions.
- Execute approved actions through controlled tools.
- Interact with the local system and supported services.
- Keep personal information private and under user control.

## Current Features

### 1. Local Intelligence
- Local LLM integration through Ollama.
- Support for `llama3.2:latest`.
- Embedding generation using `nomic-embed-text`.

### 2. Memory Engine
- SQLite-based memory storage.
- Fernet encryption for stored personal content and embeddings.
- Encryption key management through macOS Keychain.
- Semantic memory retrieval using embeddings.
- Local memory-based answer generation.
- Structured memory metadata.
- Duplicate detection and memory update history.

### 3. Action Engine
Initial action infrastructure is implemented:

- Tool registry.
- Tool definitions and permission levels.
- Action execution framework.
- Initial permission manager.

The approval workflow and permission enforcement are still under development.

## Architecture

SHWAN is being developed with separate components for different responsibilities.

```text
SHWAN/
├── assistant/
│   └── main.py
├── memory/
│   ├── database.py
│   └── ...
├── tools/
│   ├── registry.py
│   ├── action_engine.py
│   └── permissions.py
├── .gitignore
└── README.md
```

## Technology Stack

- **Language:** Python
- **LLM Runtime:** Ollama
- **Database:** SQLite
- **Encryption:** Fernet
- **Key Management:** macOS Keychain
- **Embeddings:** nomic-embed-text
- **

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2
ollama pull nomic-embed-text
python -m memory.setup_key
python -m assistant.main
```

## What SHWAN can do

- Remember facts after you approve them; `forget that ...` deletes them.
- `I finished learning ...` moves a fact into the past.
- Open apps, search file names and set reminders on macOS, each with your approval.

## Voice (push-to-talk)

Use a Python 3.12 environment on an Apple Silicon Mac:

```bash
brew install python@3.12 whisper-cpp
python3.12 -m venv .venv-voice
source .venv-voice/bin/activate
pip install -r requirements-voice.txt
mkdir -p ~/.shwan/models
curl -L -o ~/.shwan/models/ggml-small.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin
python -m assistant.main
```

Type `/voice`, press Enter, speak, then press Enter again. Recordings are deleted
after transcription. Memory and action approvals are typed.
The voice model downloads from Hugging Face on first use.
