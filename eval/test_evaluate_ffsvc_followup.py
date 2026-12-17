import unittest
from dataclasses import replace

import numpy as np

from evaluate_ffsvc_calibration import select_visits
from evaluate_ffsvc_cross_visit import Clip
from evaluate_ffsvc_followup import (
    check_distinct, compare_methods, fit_strategies, galleries, known_outcomes, verify_baseline,
)
from voice_match import VOICE_DIMENSIONS


def axis(i):
    row = [0.] * VOICE_DIMENSIONS
    row[i] = 1.
    return row


def probe(person, distance=100, status="scored"):
    return dict(speaker=person, expected_known=person in ("a", "b"), device="PAD",
                distance_cm=distance, comparison=status)


class FrozenVisitTest(unittest.TestCase):
    def test_excludes_other_channels_and_does_not_reuse_calibration_strangers(self):
        original = Clip("a", "T", "PAD", 100, "left", "first")
        clips = {
            "seen": original, "other-mic": replace(original, distance_cm=300),
            "fresh": replace(original, utterance="new"),
            "fresh-copy": replace(original, utterance="new", device="I"),
            "new-F": replace(original, visit="F", speaker="b"),
            "old-unknown": replace(original, speaker="c"), "new-unknown": replace(original, speaker="d"),
        }
        _, probes = select_visits(clips, {"seen"}, clips)
        self.assertEqual(probes["T"], {"fresh", "new-unknown"})

    def test_only_frozen_f_used_for_all_three_methods(self):
        choices = {"a": ["low", "first", "second"], "b": ["only"], "missing": []}
        quality = {name: dict(low_level=name == "low", weight=weight)
                   for name, weight in (("low", 8), ("first", 4), ("second", 2), ("only", 1))}
        vectors = dict(first=axis(0), second=axis(1), only=axis(2), low=axis(3),
                       known=axis(0), stranger=axis(4), later=axis(1))
        calibration = {"known": probe("a"), "stranger": probe("c")}
        selected, methods = fit_strategies(choices, quality, vectors, calibration)
        self.assertEqual(selected, {"a": ["first", "second"], "b": ["only"]})
        self.assertEqual([len(gallery) for gallery, _, _ in methods.values()], [2, 3, 2])
        center = methods["normalized_average"][0][0][1]
        np.testing.assert_allclose(center[:3], [2 ** -.5, 2 ** -.5, 0])
        self.assertEqual(methods["normalized_average"][0][1], ("b", axis(2)))
        vectors["later"] = axis(3)
        self.assertEqual(fit_strategies(choices, quality, vectors, calibration), (selected, methods))

    def test_holdout_counts_keep_failed_enrollment_and_quality_separate(self):
        selected = {"a": ["a1"], "b": ["b1"]}
        vectors = dict(a1=axis(0), b1=axis(1), near=axis(0), far=axis(0), u=axis(2), v=axis(2))
        thresholds = dict(candidate_threshold=.7, minimum_gap=.1, review_threshold=.5)
        methods = {method: (gallery, thresholds, {}) for method, gallery in galleries(selected, vectors).items()}
        rows = {"near": probe("a"), "far": probe("b", 300), "u": probe("d"), "v": probe("d", 300),
                "quiet": probe("a", status="probe_rejected"),
                "missing": probe("b", status="enrollment_rejected")}
        result, listening = compare_methods(methods, selected, vectors, rows)
        for report in result.values():
            self.assertEqual(report["known_outcomes"], dict(correct_candidate=1, wrong_top_rank=1,
                                                            probe_rejected=1, enrollment_rejected=1))
            self.assertEqual(report["followup"]["totals"]["known"]["false_candidate"], 1)
            self.assertEqual(report["followup"]["totals"]["unknown"]["rejected"], 2)
            self.assertEqual(report["followup"]["missing_enrollment"], 1)
        self.assertEqual(listening["known"], 2)
        self.assertEqual(listening["correct_after"], 1)

    def test_threshold_causes_do_not_double_count_and_ties_pass(self):
        rows = {i: dict(probe("a"), correct_top_rank=True, score=s, gap=g)
                for i, (s, g) in enumerate([(.5, .2), (.5, .1), (.4, .2), (.4, .1)])}
        result = known_outcomes(rows, dict(candidate_threshold=.5, minimum_gap=.2))
        self.assertEqual(result, dict(correct_candidate=1, below_gap_only=1, below_score_only=1, below_both=1))

    def test_drift_and_repeated_audio_stop_comparison(self):
        baseline = dict(status="diagnostic", inference={"quality_version": "v1"}, enrollment={"a": "old"})
        with self.assertRaisesRegex(ValueError, "inference"):
            verify_baseline(baseline, {}, {"quality_version": "v2"})
        with self.assertRaisesRegex(ValueError, "enrollment"):
            verify_baseline(baseline, {"enrollment": {"a": "new"}}, baseline["inference"])
        a = dict(wav_sha256="one", source_sha256="raw-a")
        b = dict(wav_sha256="one", source_sha256="raw-b")
        with self.assertRaisesRegex(ValueError, "wav_sha256"):
            check_distinct({"a": a}, {"b": b})
        with self.assertRaisesRegex(ValueError, "source_sha256"):
            check_distinct({}, {"a": a, "b": a})
