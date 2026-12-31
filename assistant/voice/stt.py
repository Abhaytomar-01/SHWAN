"""Speech to text with a local whisper.cpp binary."""
import os
import re
import shutil
import subprocess
from pathlib import Path

TURBO_SIZE = 1624555275


def select_model(directory=None, override=None):
    """Prefer the complete Turbo download, while respecting an explicit path."""
    if override:
        return Path(override).expanduser()
    directory = Path(directory) if directory is not None else Path.home() / ".shwan/models"
    turbo = directory / "ggml-large-v3-turbo.bin"
    try:
        if turbo.is_file() and turbo.stat().st_size == TURBO_SIZE:
            return turbo
    except OSError:
        pass
    return directory / "ggml-small.bin"


MODEL_PATH = select_model(override=os.environ.get("SHWAN_WHISPER_MODEL"))


def check_ready():
    try:
        import webrtcvad  # noqa: F401
    except ImportError as error:
        raise RuntimeError("Install speech detection with: python -m pip install webrtcvad-wheels") from error
    if not shutil.which("whisper-cli"):
        raise RuntimeError("whisper-cli not found. Run: brew install whisper-cpp")
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Whisper model not found at {MODEL_PATH}. See README.")
    print(f"[SHWAN speech recognition model: {MODEL_PATH.name}]")


def transcribe(path, language="auto", *, prompt=None, timeout=120):
    args = ["whisper-cli", "-m", str(MODEL_PATH), "-f", str(path),
            "-l", language, "-nt", "-np"]
    hints = (os.environ.get("SHWAN_STT_HINTS", "").strip()
             if os.environ.get("SHWAN_USE_STT_HINTS", "0") == "1" else "")
    combined_prompt = " ".join(part for part in (prompt, hints) if part)
    if combined_prompt:
        args += ["--prompt", combined_prompt]
    result = subprocess.run(
        args,
        capture_output=True, text=True, check=True, timeout=timeout,
    )
    # Drop markers such as [BLANK_AUDIO] or (music).
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", result.stdout)
    return " ".join(text.split())
