"""Push-to-talk: one recording, one reply, repeat."""
import tempfile
from pathlib import Path

from . import audio, stt, tts


def run(handle, is_exit):
    """handle(text) returns a reply or None. Approvals stay typed inside handle."""
    try:
        import sounddevice  # noqa: F401
        stt.check_ready()
    except (ImportError, OSError, RuntimeError) as error:
        print(f"SHWAN: Voice mode is not ready: {error}")
        return

    try:
        speaker = tts.Speaker()
    except Exception as error:
        print(f"[Speech output unavailable, replies will be text only: {error}]")
        speaker = None

    print("Voice mode. Press Enter to talk, or type q to leave.")

    while True:
        try:
            if input("> ").strip().lower() == "q":
                return

            # The recording is deleted as soon as it has been transcribed.
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "turn.wav"
                if audio.record_until_enter(path) < 0.5:
                    print("Too short, try again.")
                    continue
                text = stt.transcribe(path)

            if not text:
                print("I didn't catch that.")
                continue

            print(f"You said: {text}")

            if is_exit(text):
                return

            reply = handle(text)

            if reply:
                print(f"\nSHWAN: {reply}\n")
                if speaker:
                    speaker.speak(reply)

        except (KeyboardInterrupt, EOFError):
            print()
            return
        except Exception as error:
            print(f"SHWAN: Voice error: {type(error).__name__}: {error}")
