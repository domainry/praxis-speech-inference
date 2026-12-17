import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from models import (ModelSnapshotMismatch, ModelSnapshotMissing, SpeakerSnapshot, configured_speaker_snapshot,
                    model_components, model_path, verify_speaker_files)
from voiceprint import voiceprint_configuration


class SpeakerModelTest(unittest.TestCase):
    def test_snapshot_path_and_reports_use_the_same_selection(self):
        choices = {
            "campplus-zh": ("iic/speech_campplus_sv_zh-cn_16k-common", "v2.0.2", "spk_model-v2.0.2"),
            "campplus-zh-en": ("iic/speech_campplus_sv_zh_en_16k-common_advanced", "v1.0.0", "spk_model-campplus-zh-en-v1.0.0"),
        }
        for choice, (model, revision, directory) in choices.items():
            with self.subTest(choice=choice), patch.dict(os.environ, {"RECORDER_SPEAKER_MODEL": choice}):
                self.assertEqual(model_path("spk_model").name, directory)
                self.assertEqual(model_components()["spk_model"], (model, revision))
                voice = voiceprint_configuration()
                self.assertEqual((voice["model"], voice["model_revision"]), (model, revision))
        with patch.dict(os.environ, {"RECORDER_SPEAKER_MODEL": "unknown"}):
            with self.assertRaisesRegex(ValueError, "RECORDER_SPEAKER_MODEL"):
                configured_speaker_snapshot()

    def test_mismatched_weights_or_configuration_cannot_load_under_a_pinned_name(self):
        files = {"weights.pt": b"trusted weights", "config.yaml": b"trusted configuration"}
        snapshot = SpeakerSnapshot(("example", "v1"), "snapshot", tuple(
            (name, hashlib.sha256(content).hexdigest()) for name, content in files.items()
        ))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name, content in files.items():
                (folder / name).write_bytes(content)
            verify_speaker_files(folder, snapshot)
            (folder / "config.yaml").write_bytes(b"different configuration")
            with self.assertRaises(ModelSnapshotMismatch):
                verify_speaker_files(folder, snapshot)
            (folder / "weights.pt").unlink()
            with self.assertRaises(ModelSnapshotMissing):
                verify_speaker_files(folder, snapshot)
