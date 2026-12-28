"""Reject recordings with little speech before running Whisper."""
import webrtcvad

RATE = 16000
FRAME_BYTES = 640  # 20 ms, mono signed 16-bit PCM


def contains_speech(pcm, *, detector=None):
    detector = detector if detector is not None else webrtcvad.Vad(2)
    voiced = consecutive = longest = 0
    for offset in range(0, len(pcm) - FRAME_BYTES + 1, FRAME_BYTES):
        if detector.is_speech(pcm[offset:offset + FRAME_BYTES], RATE):
            voiced += 1
            consecutive += 1
            longest = max(longest, consecutive)
        else:
            consecutive = 0
    return voiced >= 6 and longest >= 3
