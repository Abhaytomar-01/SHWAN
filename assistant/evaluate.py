"""Local, opt-in voice accuracy and Ollama latency measurements."""
import argparse
import json
from pathlib import Path
import re
import tempfile
import time
import wave


def word_error_rate(reference, hypothesis):
    """Levenshtein word error rate. Empty references have no defined WER."""
    words = lambda s: re.findall(r"\w+", s.casefold())
    ref, hyp = words(reference), words(hypothesis)
    if not ref:
        return None
    row = list(range(len(hyp) + 1))
    for i, expected in enumerate(ref, 1):
        new = [i]
        for j, actual in enumerate(hyp, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (expected != actual)))
        row = new
    return row[-1] / len(ref)


def evaluate_voice(path, reference, language):
    import numpy as np
    from assistant.voice import devices, stt
    from assistant.voice.vad import contains_speech

    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != 2 or source.getcomptype() != "NONE":
            raise ValueError("Use an uncompressed 16-bit PCM WAV file.")
        channels, rate = source.getnchannels(), source.getframerate()
        pcm = source.readframes(source.getnframes())
    samples = np.frombuffer(pcm, dtype="<i2").reshape(-1, channels)
    mono = np.rint(samples.astype(np.float32).mean(axis=1)).astype(np.int16).tobytes()
    mono = devices.resample_pcm(mono, rate, 16000)
    detected = contains_speech(mono)
    start = time.perf_counter()
    text = ""
    if detected:
        with tempfile.TemporaryDirectory() as folder:
            wav_path = Path(folder) / "sample.wav"
            with wave.open(str(wav_path), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                out.writeframes(mono)
            text = stt.transcribe(wav_path, language=language)
    return {"speech_detected": detected, "transcript": text,
            "wer": word_error_rate(reference, text), "seconds": round(time.perf_counter() - start, 3)}


def benchmark_models(names, prompt, repeats=2):
    from assistant.intelligence.ollama_client import OllamaClient
    from assistant.model_router import model_roles, routing_enabled

    if not routing_enabled():
        raise ValueError("Enable SHWAN_ROUTING=on to benchmark models sequentially.")
    configured = set(model_roles().values())
    if repeats < 1 or any(name not in configured for name in names):
        raise ValueError("Use configured model names and at least one repeat.")
    results = []
    for name in names:
        client = OllamaClient(model=name)
        for run in range(1, repeats + 1):
            start = time.perf_counter()
            reply = client.chat_text([{"role": "user", "content": prompt}])
            results.append({"model": name, "run": run, "seconds": round(time.perf_counter() - start, 3),
                            "characters": len(reply)})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    voice = commands.add_parser("voice")
    voice.add_argument("wav", type=Path)
    voice.add_argument("--reference", required=True, help="Expected spoken words")
    voice.add_argument("--language", default="en")
    models = commands.add_parser("models")
    models.add_argument("--models", nargs="+", required=True, help="Configured Ollama model names")
    models.add_argument("--prompt", default="Explain how to make a simple weekly study plan.")
    models.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    result = (evaluate_voice(args.wav, args.reference, args.language) if args.command == "voice"
              else benchmark_models(args.models, args.prompt, args.repeats))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
