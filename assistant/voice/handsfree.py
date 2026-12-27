"""Local wake-phrase and end-of-speech detection for SHWAN."""
from array import array
from collections import deque
import os
from pathlib import Path
import re
import tempfile
import wave

from . import devices, stt
from assistant.voice_language import reply_language

RATE = 16000
BLOCK = 320  # 20 ms
WAKE = re.compile(
    r"^\s*(?:(?:hey|hi|hello)[\s,!.:-]+(?:shwan|shawan|shawn|schwan|shan|xuan|shuan|schwann|swan)"
    r"|listen)\b[\s,!.:;-]*", re.IGNORECASE
)
SLEEP = re.compile(
    r"^(?:stop listening|go to sleep|sleep|close (?:the )?conversation|"
    r"goodbye shwan|bye shwan)[.!?\s]*$", re.IGNORECASE
)


def wake_command(text):
    """Return the words after a wake phrase, or None if no phrase matched."""
    match = WAKE.match(text)
    return text[match.end():].strip() if match else None


def is_sleep(text):
    return bool(SLEEP.fullmatch(text.strip()))


def loud_enough(data, threshold):
    samples = array("h", data)
    return bool(samples) and sum(x * x for x in samples) >= len(samples) * threshold**2


def record_utterance(*, wait_seconds, stream_factory=None, threshold=None, silence_seconds=None):
    """Capture one utterance after speech starts, ending after a quiet gap.

    Returns PCM bytes, or None when no speech starts before the timeout.
    The input stream is closed before transcription and playback.
    """
    rate = RATE
    device_options = {}
    if stream_factory is None:
        import sounddevice as sd
        device, rate = devices.input_settings()
        device_options = {"device": device}
        stream_factory = lambda **options: devices.open_stream(
            lambda: sd.RawInputStream(**options)
        )
    block_size = round(rate * BLOCK / RATE)
    if threshold is None:
        threshold = int(os.environ.get("SHWAN_VAD_THRESHOLD", "450"))
    if threshold <= 0:
        raise ValueError("SHWAN_VAD_THRESHOLD must be positive")
    if silence_seconds is None:
        silence_seconds = float(os.environ.get("SHWAN_END_SILENCE_SECONDS", "2.2"))
    if not 0.3 <= silence_seconds <= 10:
        raise ValueError("SHWAN_END_SILENCE_SECONDS must be between 0.3 and 10")
    quiet_blocks = max(1, int(silence_seconds * rate / block_size))
    preroll = deque(maxlen=20)
    chunks = []
    quiet = voiced = 0
    with stream_factory(samplerate=rate, channels=1, dtype="int16",
                        blocksize=block_size, **device_options) as stream:
        elapsed = 0
        while True:
            data, _overflow = stream.read(block_size)
            elapsed += 1
            data = bytes(data)
            active = loud_enough(data, threshold)
            preroll.append(data)
            if not chunks:
                if not active:
                    if elapsed >= max(1, int(wait_seconds * rate / block_size)):
                        return None
                    continue
                chunks.extend(preroll)
                voiced = 1
                continue
            chunks.append(data)
            if active:
                voiced += 1
                quiet = 0
            else:
                quiet += 1
            if quiet >= quiet_blocks or len(chunks) >= 2250:
                break
    if voiced < 6:
        return None
    return devices.resample_pcm(b"".join(chunks), rate, RATE)


def transcribe_pcm(pcm, language):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "turn.wav"
        with wave.open(str(path), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(RATE)
            file.writeframes(pcm)
        return stt.transcribe(path, language=language)


def run(handle, is_exit, speaker, language):
    """Listen for a wake phrase, then accept turns until sleep or inactivity."""
    active = False
    print('Hands-free voice mode. Say "hey Shwan", "hi Shwan", or "listen".')
    print('Say "stop listening" or "go to sleep" to end the conversation.')
    print("Press Ctrl+C to leave hands-free mode.")
    try:
        while True:
            pcm = record_utterance(wait_seconds=18 if active else 4)
            if pcm is None:
                if active:
                    active = False
                    print("[SHWAN sleeping]")
                continue
            # Wake phrases are English even when the conversation is in Hindi.
            text = transcribe_pcm(pcm, language if active else "en").strip()
            if not text:
                continue
            if not active:
                command = wake_command(text)
                if command is None:
                    continue
                active = True
                print("[SHWAN awake]")
                print("[Listening for your turn]")
                if not command:
                    continue
                text = command
            else:
                command = wake_command(text)
                if command is not None:
                    text = command
                if not text:
                    continue
            print(f"You said: {text}")
            if is_sleep(text):
                active = False
                print("[SHWAN sleeping]")
                continue
            if is_exit(text):
                return
            reply = handle(text, language=language)
            if reply:
                print(f"\nSHWAN: {reply}\n")
                if speaker:
                    try:
                        speaker.speak(reply, language=reply_language(reply, language))
                    except Exception as error:
                        from assistant.development import record_event
                        record_event("speech_output_error")
                        print(f"[Speech output failed: {type(error).__name__}: {error}]")
                print("[Listening for your next turn]")
    except (KeyboardInterrupt, EOFError):
        print("\nHands-free mode ended.")
