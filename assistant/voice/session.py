"""Push-to-talk: one recording, one reply, repeat."""
import tempfile
from pathlib import Path

from . import audio, stt, tts
from assistant.voice_language import default_language, reply_language


def run(handle, is_exit, *, hands_free=False):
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

    language = default_language()
    if hands_free:
        from . import handsfree
        try:
            handsfree.run(handle, is_exit, speaker, language)
        except Exception as error:
            print(f"SHWAN: Hands-free error: {type(error).__name__}: {error}")
        return
    print(f"Voice mode ({language}). Enter to talk, q to leave.")
    print("Type /english, /hindi, or /auto to change language.")

    while True:
        try:
            command = input("> ").strip().lower()
            if command == "q":
                return
            modes = {"/english": "en", "/hindi": "hi", "/auto": "auto"}
            if command in modes:
                language = modes[command]
                print(f"Voice language: {language}")
                continue
            if command:
                print("Press Enter to talk, or type q to leave.")
                continue

            # The recording is deleted as soon as it has been transcribed.
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "turn.wav"
                if audio.record_until_enter(path) < 0.5:
                    print("Too short, try again.")
                    continue
                text = stt.transcribe(path, language=language)

            if not text:
                print("I didn't catch that.")
                continue

            print(f"You said: {text}")

            if is_exit(text):
                return

            reply = handle(text, language=language)

            if reply:
                print(f"\nSHWAN: {reply}\n")
                if speaker:
                    speaker.speak(reply, language=reply_language(reply, language))

        except (KeyboardInterrupt, EOFError):
            print()
            return
        except Exception as error:
            print(f"SHWAN: Voice error: {type(error).__name__}: {error}")

