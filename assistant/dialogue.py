"""Conversation responses and correction handling without starting a task plan."""
from difflib import SequenceMatcher
import re

from assistant.voice_language import language_instruction
from assistant.model_router import escalate_to_heavy, record_turn_outcome


def is_correction(text):
    return bool(re.search(
        r"\b(?:i (?:didn't|did not) say|i (?:said|meant)|that's not what i meant|"
        r"that is not what i meant|(?:you(?:'re| are)|are you) repeat(?:ing)?|"
        r"you keep (?:asking|repeating)|stop (?:asking|repeating)|"
        r"why (?:are|were|do|did) (?:you|u) (?:keep )?(?:asking|ask|repeating|repeat)|"
        r"(?:please )?answer (?:my|the) question|just answer me)\b",
        text.replace("’", "'"), re.I,
    ))


def is_conversation(text):
    return bool(re.match(
        r"\s*(?:what(?:'s| (?:is|are|do|does|would|should))|why\b|how (?:is|are|does|do|can|would)|"
        r"(?:can|could) you explain\b|explain\b|tell me (?:about|why|how|what)\b|"
        r"i (?:think|believe|feel)\b)", text.replace("’", "'"), re.I
    ))


def _repeats(reply, previous):
    def clean(value):
        return " ".join(re.findall(r"\w+", value.casefold()))
    a, b = clean(reply), clean(previous)
    return bool(a and b and SequenceMatcher(None, a, b).ratio() >= 0.76)


def answer(client, history, text, *, reply_language=None):
    system = (
        "You are SHWAN, a helpful conversational assistant. Respond to the latest user message "
        "using the recent conversation. Answer questions directly and give a useful view. "
        "When corrected, acknowledge the correction and adjust your understanding. "
        "If speech transcription is unclear, do not invent the intended word or keep asking "
        "about the same word. Use the clear parts of the conversation. "
        "Do not repeat a previous question or ask follow-up questions by default. "
        "If the user asks why you are asking questions, acknowledge the unnecessary "
        "question and answer the underlying request when possible. "
        "Do not claim to have learned or saved a fact permanently. Keep replies concise. "
        + language_instruction(reply_language)
    )
    turns = [{"role": m["role"], "content": m["content"]} for m in history[-12:]
             if isinstance(m, dict) and m.get("role") in ("user", "assistant")
             and isinstance(m.get("content"), str)]
    if not turns or turns[-1] != {"role": "user", "content": text}:
        turns.append({"role": "user", "content": text})
    previous = next((m["content"] for m in reversed(turns) if m["role"] == "assistant"), "")
    messages = [{"role": "system", "content": system}] + turns
    reply = client.chat_text(messages).strip()
    if not reply or _repeats(reply, previous) or (is_correction(text) and reply.endswith("?")):
        record_turn_outcome(False)
        if escalate_to_heavy():
            print("[SHWAN escalating conversation to heavy model]")
        messages[0] = {"role": "system", "content": system +
                       " Your last answer repeated the conversation. Give a fresh, direct "
                       "response to the correction or latest request without asking a question."}
        reply = client.chat_text(messages).strip()
    if not reply or _repeats(reply, previous) or (is_correction(text) and reply.endswith("?")):
        return "Sorry, I got stuck repeating myself. I'll drop that question and follow your lead."
    record_turn_outcome(True)
    return reply
