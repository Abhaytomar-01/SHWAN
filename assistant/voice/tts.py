"""Text to speech with Kokoro on Apple Silicon."""
import os
import re
from assistant.voice_language import kokoro_voice


def speakable(text):
    """Remove code blocks, links and markdown so they are not read aloud."""
    text = re.sub(r"```.*?```", " The code is on screen. ", text, flags=re.DOTALL)
    text = re.sub(r"https?://\S+", " a link ", text)
    text = re.sub(r"[*_`#>]+", "", text)
    return " ".join(text.split())


def pronounce_names(text, language):
    # Kokoro reads uppercase SHWAN as individual letters without this override.
    spoken = "श्वान" if language == "hi" else "[Shwan](/ʃwˈɑn/)"
    return re.sub(r"\bshwan\b", spoken, text, flags=re.IGNORECASE)


class Speaker:
    def __init__(self):
        from kokoro_mlx import KokoroTTS
        self.engine = KokoroTTS.from_pretrained()

    def speak(self, text, *, language="en", interruptible=False):
        text = pronounce_names(speakable(text), language)
        if text:
            result = self.engine.generate(
                text, voice=kokoro_voice(language), language=language
            )
            if interruptible:
                return play_audio(result.audio, result.sample_rate, interruptible=True)
            return play_audio(result.audio, result.sample_rate)


def play_audio(audio, sample_rate, *, interruptible=False):
    """Play on the selected output device and wait before reopening the mic."""
    import numpy as np
    import sounddevice as sd

    audio = np.asarray(audio, dtype=np.float32)
    if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
        raise RuntimeError("Kokoro returned empty or silent audio.")
    selected = os.environ.get("SHWAN_OUTPUT_DEVICE")
    device = int(selected) if selected else None
    from . import devices
    info = sd.query_devices(device, "output")
    rate = int(info["default_samplerate"])
    print(f"[SHWAN audio output: {info['name']} at {rate} Hz]")
    audio = devices.resample_audio(audio, sample_rate, rate)
    from contextlib import nullcontext
    from . import barge
    monitor = barge.watch_interrupt() if interruptible else nullcontext(None)
    stopped = False
    with monitor as interrupted:
        with devices.open_stream(lambda: sd.OutputStream(
            samplerate=rate, channels=1, dtype="float32", device=device
        )) as stream:
            block = max(1, round(rate * 0.05))
            for start in range(0, len(audio), block):
                if interrupted is not None and interrupted.is_set():
                    stream.abort()
                    stopped = True
                    break
                stream.write(audio[start:start + block].reshape(-1, 1))
    devices.settle_audio()
    return stopped

