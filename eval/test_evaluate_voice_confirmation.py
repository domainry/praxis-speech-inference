import unittest

from evaluate_voice_confirmation import choose_threshold, control_windows, outcome, totals


def segment(speaker, start, end):
    return {"speaker": speaker, "start_ms": start, "end_ms": end}


class VoiceConfirmationEvaluationTest(unittest.TestCase):
    def test_controls_join_contiguous_solo_speech_without_crossing_overlap(self):
        segments = [segment("a", 0, 1500), segment("a", 1500, 5200), segment("b", 3000, 3600)]
        self.assertEqual(control_windows(segments), {"a": (0, 3000)})
        self.assertEqual(outcome(segments, 0, 3000, "a"), "same")
        self.assertEqual(outcome(segments, 0, 3000, "b"), "different")
        self.assertEqual(outcome(segments, 0, 4000, "a"), "mixed")

    def test_threshold_requires_scored_same_and_different_controls(self):
        same = {"expected": "same", "similarity": 0.62}
        different = {"expected": "different", "similarity": 0.28}
        unavailable = {"expected": "different", "similarity": None}
        self.assertIsNone(choose_threshold([same, unavailable]))
        self.assertEqual(choose_threshold([same, different, unavailable]), 0.30)
        counts = totals([same, different, unavailable], 0.30)
        self.assertEqual(counts["different"], {"total": 2, "scored": 1, "reference_rejected": 1, "accepted": 0})
