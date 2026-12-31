import unittest
from unittest.mock import patch

from assistant import voice_language
from assistant.voice import stt, tts


class LanguageTests(unittest.TestCase):
    def test_default_and_switching_settings(self):
        with patch.dict("os.environ", {"SHWAN_LANGUAGE": "en"}, clear=True):
            self.assertEqual(voice_language.default_language(), "en")
        self.assertEqual(voice_language.reply_language("Hello", "auto"), "en")
        self.assertEqual(voice_language.reply_language("नमस्ते", "auto"), "hi")

    @patch("assistant.voice.stt.subprocess.run")
    def test_whisper_language(self, run):
        run.return_value.stdout = " Hello there. "
        self.assertEqual(stt.transcribe("turn.wav", language="en"), "Hello there.")
        args = run.call_args.args[0]
        self.assertEqual(args[args.index("-l") + 1], "en")

    def test_speak_uses_selected_voice(self):
        with patch.dict("os.environ", {}, clear=True):
            speaker = tts.Speaker.__new__(tts.Speaker)
            with patch("assistant.voice.tts.kokoro_voice", return_value="hf_alpha"), \
                 patch("assistant.voice.tts.play_audio") as play:
                from unittest.mock import Mock
                speaker.engine = Mock()
                speaker.engine.generate.return_value.audio = [0.1]
                speaker.engine.generate.return_value.sample_rate = 24000
                speaker.speak("नमस्ते", language="hi")
                speaker.engine.generate.assert_called_once_with(
                    "नमस्ते", voice="hf_alpha", language="hi"
                )
                play.assert_called_once_with([0.1], 24000)


if __name__ == "__main__":
    unittest.main()
