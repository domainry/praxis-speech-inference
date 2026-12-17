import tempfile
import unittest
from pathlib import Path

from evaluate_ffsvc_cross_visit import Clip, holdout_names, read_verified_prefix, score_outcomes


class FrozenHoldoutTest(unittest.TestCase):
    def test_excludes_another_device_recording_of_the_same_utterance(self):
        metadata = {
            "previous": Clip("p1", "S", "I", 100, "near", "0020"),
            "duplicate-utterance": Clip("p1", "S", "PAD", 300, "far", "0020"),
            "new-utterance": Clip("p1", "S", "I", 300, "far", "0021"),
            "later-visit": Clip("p1", "T", "I", 300, "far", "0020"),
            "other-speaker": Clip("p2", "S", "I", 300, "far", "0020"),
        }
        self.assertEqual(holdout_names(metadata, ["previous"], metadata),
                         {"new-utterance", "later-visit", "other-speaker"})

    def test_rejects_a_different_prefix_before_using_its_wavs(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "archive.tar.gz"
            prefix = Path(directory) / "prefix.tar.gz"
            archive.write_bytes(b"sample archive")
            prefix.write_bytes(b"another")
            with self.assertRaisesRegex(ValueError, "does not match"):
                read_verified_prefix(archive, prefix)

    def test_separates_missing_gallery_references_from_probe_quality(self):
        probes = {
            "missing": {"comparison": "enrollment_rejected", "expected_known": True, "distance_cm": 300},
            "quiet": {"comparison": "probe_rejected", "expected_known": True, "distance_cm": 300},
            "unknown": {"comparison": "scored", "expected_known": False, "correct_top_rank": False,
                        "score": .52, "gap": .12, "distance_cm": 100},
        }
        result = score_outcomes({"probes": probes}, {"score": .5, "margin": .1})
        self.assertEqual(result["all"]["known_total"], 2)
        self.assertEqual(result["at_least_3m"]["known_enrollment_rejected"], 1)
        self.assertEqual(result["at_least_3m"]["known_quality_rejected"], 1)
        self.assertEqual(result["at_most_1m"]["unknown_candidates"], 1)
