"""Local chat model selection. Embedding models are configured separately."""
import os


def get_chat_model():
    return os.environ.get("SHWAN_CHAT_MODEL", "qwen3:8b").strip() or "qwen3:8b"
