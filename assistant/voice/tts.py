"""Text to speech with Kokoro on Apple Silicon."""
import os
import re

VOICE = os.environ.get("SHWAN_VOICE", "af_heart")


def speakable(text):
    """Remove code blocks, links and markdown so they are not read aloud."""
    text = re.sub(r"```.*?```", " The code is on screen. ", text, flags=re.DOTALL)
    text = re.sub(r"https?://\S+", " a link ", text)
    text = re.sub(r"[*_`#>]+", "", text)
    return " ".join(text.split())


class Speaker:
    def __init__(self):
        from kokoro_mlx import KokoroTTS
        self.engine = KokoroTTS.from_pretrained()

    def speak(self, text):
        text = speakable(text)
        if text:
            # Blocks until playback ends, so SHWAN never records itself.
            self.engine.speak(text, voice=VOICE, stream=True)
