"""Language settings shared by SHWAN's whisper.cpp and Kokoro adapters."""
import os

LANGUAGES = {"english": "en", "hindi": "hi", "auto": "auto"}

IDENTITY_PROMPT = (
    "You are SHWAN, a personal AI assistant created by Abhay. "
    "When asked who created you, say that Abhay created you. "
    "Reply in the user's language and keep spoken replies concise and natural."
)


def default_language():
    code = os.environ.get("SHWAN_LANGUAGE", "en").lower()
    if code not in LANGUAGES.values():
        raise ValueError("SHWAN_LANGUAGE must be en, hi, or auto")
    return code


def reply_language(text, mode):
    """Use the selected mode; in auto mode use Devanagari as a hint."""
    if mode == "auto":
        return "hi" if any("\u0900" <= c <= "\u097f" for c in text) else "en"
    return mode


def language_instruction(language):
    if language in (None, "auto"):
        return ""
    if language == "en":
        return "Reply entirely in English using the Latin alphabet. Do not use Hindi or Hinglish."
    if language == "hi":
        return "Reply in natural Hindi using Devanagari script."
    raise ValueError("Expected en, hi, or auto")


def kokoro_voice(language):
    if language == "hi":
        return os.environ.get("SHWAN_HINDI_VOICE", "hf_alpha")
    if language == "en":
        return os.environ.get("SHWAN_VOICE", "af_heart")
    raise ValueError("Expected en or hi")
