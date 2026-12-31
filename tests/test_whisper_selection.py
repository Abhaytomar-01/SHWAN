from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from assistant.voice.stt import select_model, TURBO_SIZE


class WhisperSelectionTests(unittest.TestCase):
    def test_prefers_complete_turbo_and_respects_override(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            turbo = directory / "ggml-large-v3-turbo.bin"
            self.assertEqual(select_model(directory).name, "ggml-small.bin")
            turbo.write_bytes(b"partial")
            self.assertEqual(select_model(directory).name, "ggml-small.bin")
            with turbo.open("wb") as file:
                file.truncate(TURBO_SIZE)
            self.assertEqual(select_model(directory), turbo)
            self.assertEqual(select_model(directory, "~/custom.bin"), Path.home() / "custom.bin")


if __name__ == "__main__":
    unittest.main()
