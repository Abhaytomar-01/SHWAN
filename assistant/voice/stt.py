"""Speech to text with a local whisper.cpp binary."""
import os
import re
import shutil
import subprocess
from pathlib import Path

MODEL_PATH = Path(os.environ.get(
    "SHWAN_WHISPER_MODEL", "~/.shwan/models/ggml-small.bin")).expanduser()


def check_ready():
    if not shutil.which("whisper-cli"):
        raise RuntimeError("whisper-cli not found. Run: brew install whisper-cpp")
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Whisper model not found at {MODEL_PATH}. See README.")


def transcribe(path, language="auto"):
    result = subprocess.run(
        ["whisper-cli", "-m", str(MODEL_PATH), "-f", str(path),
         "-l", language, "-nt", "-np"],
        capture_output=True, text=True, check=True, timeout=120,
    )
    # Drop markers such as [BLANK_AUDIO] or (music).
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", result.stdout)
    return " ".join(text.split())
