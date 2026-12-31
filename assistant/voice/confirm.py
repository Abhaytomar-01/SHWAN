"""Spoken yes/no approval for saving memories. Silence or doubt means no."""
import re

YES = re.compile(
    r"(?:yes|yeah|yep|haan|haa|han|ha|हाँ|हां|जी हाँ|जी हां)"
    r"(?: (?:yes|please|save it|save this|you can|save kar lo|kar lo))?|"
    r"(?:save it|save this|save kar lo)"
)

# Set only while a voice session is running: ask(question) -> bool
ask = None


def is_yes(text):
    words = " ".join(re.sub(r"[.,!?।]", " ", text.casefold()).split())
    return bool(YES.fullmatch(words))


def make_asker(speaker, language, record, transcribe):
    def asker(question):
        print(f"\nSHWAN: {question} (say yes or no)")
        try:
            if speaker:
                # Playback finishes before the microphone opens.
                speaker.speak(question, language="en")
            pcm = record(wait_seconds=8, silence_seconds=1.2)
            heard = transcribe(pcm, language).strip() if pcm else ""
        except (Exception, KeyboardInterrupt) as error:
            print(f"[Could not hear an answer: {type(error).__name__}]")
            return False
        print(f"You said: {heard or '(nothing)'}")
        return is_yes(heard)

    return asker
