import unittest

from compare_voice_overlap import has_solo_activity, predicts_overlap
from evaluate_voice_overlap import counts, reference_class


def speech(start, end, speaker):
    return {"start_ms": start, "end_ms": end, "speaker": speaker}


class OverlapEvaluationTest(unittest.TestCase):
    def test_context_counts_only_overlap_inside_the_probe(self):
        spans = [speech(0, 6000, "a"), speech(5500, 6500, "b")]
        self.assertFalse(predicts_overlap(spans, 0, 3000))
        self.assertTrue(predicts_overlap(spans, 3000, 6000))

    def test_repeated_intervals_for_one_speaker_are_not_overlap(self):
        spans = [speech(0, 3000, "a"), speech(500, 1800, "a")]
        self.assertFalse(predicts_overlap(spans, 0, 3000))

    def test_solo_candidate_requires_enough_speech_and_rules_out_another_speaker(self):
        self.assertTrue(has_solo_activity([speech(200, 2400, "a")], 0, 3000))
        self.assertFalse(has_solo_activity([speech(200, 1800, "a")], 0, 3000))
        self.assertFalse(has_solo_activity([speech(0, 2000, "a"), speech(2100, 2700, "b")], 0, 3000))

    def test_adjacent_overlap_intervals_count_as_continuous(self):
        spans = [speech(0, 3000, "a"), speech(900, 1050, "b"), speech(1050, 1200, "c")]
        self.assertEqual(reference_class(spans, 0, 3000), ("mixed", 300))

    def test_short_separated_overlap_is_not_counted_as_continuous(self):
        spans = [speech(0, 3000, "a"), speech(500, 650, "b"), speech(900, 1050, "b")]
        self.assertEqual(reference_class(spans, 0, 3000), ("brief_overlap", 150))

    def test_turns_without_overlap_are_not_single_speaker_probes(self):
        spans = [speech(0, 2200, "a"), speech(2200, 3000, "b")]
        self.assertEqual(reference_class(spans, 0, 3000), ("turns_or_silence", 0))

    def test_rates_exclude_probes_without_a_clear_reference(self):
        summary = counts([
            {"reference": "mixed", "rejected_for_overlap": False},
            {"reference": "mixed", "rejected_for_overlap": True},
            {"reference": "solo", "rejected_for_overlap": True},
            {"reference": "brief_overlap", "rejected_for_overlap": None},
        ])
        self.assertEqual(summary["mixed_allow_rate"], 0.5)
        self.assertEqual(summary["solo_reject_rate"], 1.0)
