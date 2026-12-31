"""Microphone capture. The mic is open only while a turn is being recorded."""
import wave

SAMPLE_RATE = 16000  # what Whisper expects
MAX_SECONDS = 60


def record_until_enter(path, stream_factory=None, wait=input):
    """Record 16 kHz mono audio until Enter is pressed. Returns seconds recorded."""
    if stream_factory is None:
        import sounddevice
        stream_factory = sounddevice.RawInputStream

    chunks = []
    limit = SAMPLE_RATE * 2 * MAX_SECONDS  # 2 bytes per sample
    size = 0

    def collect(data, frames, time_info, status):
        nonlocal size
        if size < limit:
            chunks.append(bytes(data))
            size += len(chunks[-1])

    with stream_factory(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                        callback=collect):
        wait("Listening... press Enter to stop. ")

    audio = b"".join(chunks)[:limit]
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(audio)
    return len(audio) / (SAMPLE_RATE * 2)
