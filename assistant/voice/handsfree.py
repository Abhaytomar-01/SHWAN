"""Local wake-phrase and end-of-speech detection for SHWAN."""
from array import array
from collections import deque
import os
from pathlib import Path
import re
import tempfile
import time
import wave

from . import devices, stt
from assistant.voice_language import reply_language

RATE = 16000
BLOCK = 320  # 20 ms
WAKE = re.compile(
    r"^\s*(?:(?:hey|hi|hello|hai)[\s,!.:-]+(?:shwan|shawan|shawn|schwan|shan|xuan|shuan|schwann|swan)"
    r"|listen)\b[\s,!.:;-]*", re.IGNORECASE
)
SLEEP = re.compile(
    r"^(?:stop listening|go to sleep|sleep|close (?:the )?conversation|"
    r"goodbye shwan|bye shwan)[.!?\s]*$", re.IGNORECASE
)


def wake_command(text):
    """Return the words after a wake phrase, or None if no phrase matched."""
    match = WAKE.match(text)
    if not match:
        return None
    rest = text[match.end():].strip()
    if re.fullmatch(r"(?:listen[\s,!.:;-]*)+", rest, flags=re.IGNORECASE):
        return ""
    return rest


def is_sleep(text):
    return bool(SLEEP.fullmatch(text.strip()))


def is_speaker_echo(text, spoken, *, seconds_since_playback):
    """Ignore short verbatim fragments just after speaker playback."""
    if not spoken or not 0 <= seconds_since_playback <= 5:
        return False
    words = re.findall(r"\w+", text.casefold())
    output = re.findall(r"\w+", spoken.casefold())
    if not 2 <= len(words) <= 6:
        return False
    edge = output[:8] + ["__boundary__"] + output[-8:]
    return any(edge[i:i + len(words)] == words for i in range(len(edge) - len(words) + 1))


def loud_enough(data, threshold):
    samples = array("h", data)
    return bool(samples) and sum(x * x for x in samples) >= len(samples) * threshold**2


class AdaptiveGate:
    """Estimate the quiet-room level from recent non-speech blocks."""

    def __init__(self):
        self.levels = deque([45.0] * 15, maxlen=100)

    def threshold(self):
        levels = sorted(self.levels)
        floor = levels[len(levels) // 5]
        return max(180.0, floor * 3.0 + 70.0)

    def observe_quiet(self, level):
        self.levels.append(level)


def block_level(data):
    samples = array("h", data)
    return (sum(x * x for x in samples) / len(samples)) ** 0.5 if samples else 0.0


def record_utterance(*, wait_seconds, stream_factory=None, threshold=None, silence_seconds=None, min_voiced_blocks=4):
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
    if threshold is None and os.environ.get("SHWAN_VAD_THRESHOLD"):
        threshold = int(os.environ["SHWAN_VAD_THRESHOLD"])
    if threshold is not None and threshold <= 0:
        raise ValueError("SHWAN_VAD_THRESHOLD must be positive")
    if silence_seconds is None:
        silence_seconds = float(os.environ.get("SHWAN_END_SILENCE_SECONDS", "2.8"))
    if not 0.3 <= silence_seconds <= 10:
        raise ValueError("SHWAN_END_SILENCE_SECONDS must be between 0.3 and 10")
    quiet_blocks = max(1, int(silence_seconds * rate / block_size))
    preroll = deque(maxlen=30)
    gate = AdaptiveGate()
    chunks = []
    quiet = voiced = consecutive = 0
    with stream_factory(samplerate=rate, channels=1, dtype="int16",
                        blocksize=block_size, **device_options) as stream:
        elapsed = 0
        while True:
            data, _overflow = stream.read(block_size)
            elapsed += 1
            data = bytes(data)
            level = block_level(data)
            gate_level = threshold if threshold is not None else gate.threshold()
            active = level >= gate_level
            preroll.append(data)
            if not chunks:
                if active:
                    consecutive += 1
                else:
                    consecutive = 0
                    if threshold is None:
                        gate.observe_quiet(level)
                if consecutive < 2:
                    if elapsed >= max(1, int(wait_seconds * rate / block_size)):
                        return None
                    continue
                chunks.extend(preroll)
                voiced = consecutive
                continue
            chunks.append(data)
            # A slightly lower release threshold preserves quiet word endings.
            if level >= gate_level * 0.75:
                voiced += 1
                quiet = 0
            else:
                quiet += 1
            if quiet >= quiet_blocks or len(chunks) >= 1500:
                break
    if voiced < min_voiced_blocks:
        return None
    return devices.resample_pcm(b"".join(chunks), rate, RATE)


def transcribe_pcm(pcm, language, *, wake=False):
    from .vad import contains_speech
    if not contains_speech(pcm):
        return ""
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
    last_spoken = ""
    playback_ended = 0.0
    print('Hands-free voice mode. Say "hey Shwan", "hi Shwan", or "listen".')
    print('Say "stop listening" or "go to sleep" to end the conversation.')
    print('Say "stop Shwan" or "stop speaking" to interrupt a reply.')
    print("Press Ctrl+C to leave hands-free mode.")
    try:
        while True:
            listen_started = time.monotonic()
            if active:
                pcm = record_utterance(wait_seconds=18)
            else:
                wake_threshold = (int(os.environ["SHWAN_WAKE_THRESHOLD"])
                                  if os.environ.get("SHWAN_WAKE_THRESHOLD") else None)
                wake_silence = float(os.environ.get("SHWAN_WAKE_SILENCE_SECONDS", "2.4"))
                pcm = record_utterance(wait_seconds=60, threshold=wake_threshold,
                                       silence_seconds=wake_silence, min_voiced_blocks=4)
            if pcm is None:
                if active:
                    active = False
                    print("[SHWAN sleeping]")
                continue
            # Wake phrases are English even when the conversation is in Hindi.
            if not active:
                print("[Checking wake phrase]")
            text = transcribe_pcm(pcm, language if active else "en", wake=not active).strip()
            if not text:
                continue
            if is_speaker_echo(text, last_spoken,
                               seconds_since_playback=listen_started - playback_ended):
                print("[Ignored likely speaker echo]")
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
            reply = handle(text, language=language, source="voice")
            if reply:
                print(f"\nSHWAN: {reply}\n")
                if speaker:
                    try:
                        stopped = speaker.speak(
                            reply, language=reply_language(reply, language), interruptible=True
                        )
                        last_spoken = reply
                        playback_ended = time.monotonic()
                        if stopped:
                            print("[Speech interrupted. Please say your next request.]")
                    except Exception as error:
                        from assistant.development import record_event
                        record_event("speech_output_error")
                        print(f"[Speech output failed: {type(error).__name__}: {error}]")
                print("[Listening for your next turn]")
    except (KeyboardInterrupt, EOFError):
        print("\nHands-free mode ended.")
