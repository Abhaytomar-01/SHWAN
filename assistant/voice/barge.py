"""Listen for an explicit spoken interruption during speech playback."""
from contextlib import ExitStack, contextmanager
from queue import Empty, Full, Queue
from pathlib import Path
import os
import re
import tempfile
import threading
import wave

from . import devices, stt

INTERRUPT = re.compile(
    r"\b(?:stop[\s,!.:-]+(?:shwan|shawn|shawan|xuan|swan|speaking)|"
    r"(?:shwan|shawn|shawan)[\s,!.:-]+stop)\b", re.IGNORECASE,
)
_decode_lock = threading.Lock()


def is_interrupt(text):
    return bool(INTERRUPT.search(text))


def decode_window(pcm, rate):
    pcm = devices.resample_pcm(pcm, rate, 16000)
    from .vad import contains_speech
    if not contains_speech(pcm):
        return ""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "interrupt.wav"
        with wave.open(str(path), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(16000)
            file.writeframes(pcm)
        return stt.transcribe(path, language="en", timeout=15)


@contextmanager
def watch_interrupt():
    """Monitor the microphone only for the duration of playback."""
    import numpy as np
    import sounddevice as sd

    interrupted = threading.Event()
    done = threading.Event()
    blocks = Queue(maxsize=100)
    stack = ExitStack()
    worker = None
    enabled = os.environ.get("SHWAN_BARGE_IN", "1").casefold() not in ("0", "off", "false")
    if enabled:
        try:
            device, rate = devices.input_settings()
            block_size = round(rate * 0.02)
            threshold = float(os.environ.get("SHWAN_BARGE_THRESHOLD", "900"))
            if threshold <= 0:
                raise ValueError("SHWAN_BARGE_THRESHOLD must be positive")

            def callback(data, frames, timing, status):
                try:
                    blocks.put_nowait(bytes(data))
                except Full:
                    pass

            def detect():
                buffer = bytearray()
                window = round(rate * 1.6) * 2
                overlap = round(rate * 0.6) * 2
                while not done.is_set():
                    try:
                        buffer.extend(blocks.get(timeout=0.1))
                    except Empty:
                        continue
                    if len(buffer) < window:
                        continue
                    clip = bytes(buffer[:window])
                    del buffer[:window - overlap]
                    samples = np.frombuffer(clip, dtype=np.int16).astype(np.float32)
                    if np.sqrt(np.mean(samples * samples)) < threshold:
                        continue
                    if not _decode_lock.acquire(blocking=False):
                        continue
                    try:
                        text = decode_window(clip, rate)
                    except Exception as error:
                        if not done.is_set():
                            print(f"[Interruption check failed: {type(error).__name__}]")
                        continue
                    finally:
                        _decode_lock.release()
                    if not done.is_set() and is_interrupt(text):
                        interrupted.set()
                        return

            stack.enter_context(devices.open_stream(lambda: sd.RawInputStream(
                device=device, samplerate=rate, channels=1, dtype="int16",
                blocksize=block_size, callback=callback,
            )))
            worker = threading.Thread(target=detect, daemon=True)
            worker.start()
        except Exception as error:
            stack.close()
            worker = None
            print(f"[Spoken interruption unavailable: {type(error).__name__}: {error}]")
    try:
        yield interrupted
    finally:
        done.set()
        stack.close()
        if worker:
            worker.join(timeout=0.2)
