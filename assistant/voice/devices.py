"""Core Audio device selection, rate conversion and stream startup retries."""
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import os
import time


def _device_override(name):
    value = os.environ.get(name)
    return int(value) if value else None


@lru_cache(maxsize=1)
def input_settings():
    import sounddevice as sd

    device = _device_override("SHWAN_INPUT_DEVICE")
    if device is None:
        # Prefer the built-in microphone over a macOS aggregate device.
        for index, info in enumerate(sd.query_devices()):
            name = info["name"].casefold()
            if info["max_input_channels"] and "macbook" in name and "microphone" in name:
                device = index
                break
    info = sd.query_devices(device, "input")
    rate = int(info["default_samplerate"])
    print(f"[SHWAN audio input: {info['name']} at {rate} Hz]")
    return device, rate


@contextmanager
def open_stream(factory):
    """Retry transient PortAudio errors during stream creation and startup."""
    import sounddevice as sd

    for attempt in range(4):
        stack = ExitStack()
        try:
            stream = stack.enter_context(factory())
            break
        except sd.PortAudioError:
            stack.close()
            if attempt == 3:
                raise
            time.sleep((0.25, 0.75, 1.5)[attempt])
    try:
        yield stream
    finally:
        stack.close()


def resample_audio(audio, source_rate, target_rate):
    """Convert mono samples to the rate required by the next stage."""
    import numpy as np

    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if source_rate == target_rate or not audio.size:
        return audio
    if source_rate > target_rate:
        # Low-pass before downsampling to reduce aliasing.
        cutoff = 0.9 * target_rate / source_rate
        taps = np.arange(-31, 32, dtype=np.float64)
        kernel = cutoff * np.sinc(cutoff * taps) * np.hamming(len(taps))
        kernel /= kernel.sum()
        audio = np.convolve(audio, kernel, mode="full")[31:31 + len(audio)]
    count = max(1, round(len(audio) * target_rate / source_rate))
    return np.interp(np.arange(count) * source_rate / target_rate,
                     np.arange(len(audio)), audio).astype(np.float32)


def resample_pcm(pcm, source_rate, target_rate):
    import numpy as np

    if source_rate == target_rate:
        return pcm
    samples = np.frombuffer(pcm, dtype=np.int16)
    converted = resample_audio(samples, source_rate, target_rate)
    return np.clip(np.rint(converted), -32768, 32767).astype(np.int16).tobytes()


def settle_audio():
    # Give Core Audio time to release the output stream before reopening input.
    time.sleep(0.65)
