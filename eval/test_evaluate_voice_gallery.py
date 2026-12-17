import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from calibrate_voiceprints import Trial
from evaluate_3dspeaker_distance import Clip
from evaluate_voice_laptop_holdout import score_gallery
from evaluate_voice_probe_confirmation import confirmation
from evaluate_voice_gallery import METHODS, candidate_rows, rank, replay_baseline, train_threshold
from voice_match import VOICE_DIMENSIONS, unit_vector


class VoiceGalleryDiagnosticTest(unittest.TestCase):
    def test_added_contacts_can_reduce_the_margin_and_introduce_an_unknown_candidate(self):
        def vector(x, y, z):
            return [x, y, z] + [0] * (VOICE_DIMENSIONS - 3)

        known = Clip("known", "a", "known", "PC", 80)
        unknown = Clip("unknown", "unknown", "unknown", "PC", 80)
        probes = [known, unknown]
        results = {clip.name: {"result": "accepted"} for clip in probes}
        gallery = {"a": ("a", "a"), "b": ("b", "b")}
        expanded = gallery | {"c": ("c", "c"), "d": ("d", "d")}
        vectors = {"a": vector(1, 0, 0), "b": vector(.6, .8, 0),
                   "c": vector(.9, .435, 0), "d": vector(0, 0, 1),
                   "known": vector(1, 0, 0), "unknown": vector(0, 0, 1)}
        thresholds = {method: {"score": .8, "margin": .2} for method in METHODS}
        before, after = (score_gallery(probes, {"a"}, refs, results, vectors, thresholds)
                         for refs in (gallery, expanded))
        before_counts = before[1]["maximum_of_two"]["by_microphone"]["PC/80cm"]
        after_counts = after[1]["maximum_of_two"]["by_microphone"]["PC/80cm"]
        self.assertEqual((before_counts["correct_candidates"], before_counts["unknown_candidates"]), (1, 0))
        self.assertEqual((after_counts["correct_candidates"], after_counts["unknown_candidates"]), (0, 1))
        self.assertEqual([row["scores"]["maximum_of_two"]["leader"] for row in after[2]], ["a", "d"])
        self.assertEqual(before[0], after[0])

    def test_baseline_replay_freezes_threshold_and_preserves_planned_coverage(self):
        def probe(speaker, known, recording, score):
            return {"speaker": speaker, "known": known, "recording": recording, "split": "validation",
                    "group": "day-14", "distance_cm": None,
                    "scores": {method: {"score": score, "margin": .25, "leader": "a"} for method in METHODS}}

        study = {"planned_enrollments": {"a": ["a1", "a2"]}, "qualified_gallery": {"a": ["a1", "a2"]},
                 "probes": [probe("a", True, "known.wav", .7), probe("z", False, "unknown.wav", .55)],
                 "missing_double_enrollment_probes": {}}
        fingerprints = {name: {"wav_sha256": name} for name in ("a1", "a2", "known.wav", "unknown.wav")}
        baseline = {"scope": "public audio diagnostic", "partition": {}, "methods": {},
                    "3d_speaker": {"source_md5": "archive", "metadata_sha256": "metadata", "sources": fingerprints,
                                   "setups": {"pc": study}},
                    "smiip_tv": {"manifest_sha256": "plan", "sources": fingerprints, "results": study, "version": "v3"},
                    "shared_thresholds": {method: {"calibration_threshold": {"score": .6, "margin": .2}} for method in METHODS}}
        after = deepcopy(baseline)
        after["shared_thresholds"]["maximum_of_two"]["calibration_threshold"]["score"] = .4
        revised = after["3d_speaker"]["setups"]["pc"]
        revised.update(qualified_gallery={}, probes=[probe("z", False, "unknown.wav", .55)],
                       missing_double_enrollment_probes={"validation": 1})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "before.json"
            path.write_text(json.dumps(baseline))
            replay = replay_baseline(path, after)["setups"]["pc"]
            results = replay["methods"]["maximum_of_two"]
            self.assertFalse(replay["gallery_unchanged"])
            self.assertEqual(replay["speakers_without_qualified_references"], ["a"])
            self.assertEqual(results["threshold"], {"score": .6, "margin": .2})
            self.assertEqual(results["before"]["validation"]["correct_candidates"], 1)
            self.assertEqual(results["after"]["validation"]["known_planned_total"], 1)
            self.assertEqual(results["after"]["validation"]["known_without_two_enrollments"], 1)
            self.assertEqual(results["after"]["validation"]["unknown_candidates"], 0)
            after["3d_speaker"]["sources"]["known.wav"]["wav_sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "同一份已核验的原始录音、标准 WAV"):
                replay_baseline(path, after)

    def test_normalized_average_reduces_the_effect_of_one_strong_reference(self):
        def vector(first, second):
            return [first, second] + [0] * (VOICE_DIMENSIONS - 2)

        vectors = {"a1": vector(1, 0), "a2": vector(0, 1), "b1": vector(.8, .6), "b2": vector(.8, .6)}
        scores = rank(vectors, {"a": ("a1", "a2"), "b": ("b1", "b2")}, unit_vector(vector(1, 0)))
        self.assertEqual(scores["maximum_of_two"][0], ("a", 1))
        self.assertEqual(scores["normalized_average"][0], ("b", .8))
        self.assertEqual(scores["lower_of_two"][0], ("b", .8))

    def test_threshold_training_excludes_wrong_matches_and_unknown_speakers(self):
        strong = Trial(True, True, .84, .35, 100)
        weak = Trial(True, True, .50, .10, 100)
        wrong_contact = Trial(True, False, .73, .31, 100)
        unknown = Trial(False, False, .60, .13, 100)
        samples = [strong, weak, wrong_contact, unknown]
        threshold = train_threshold(samples)
        self.assertIsNotNone(threshold)
        self.assertEqual(candidate_rows(samples, threshold["score"], threshold["margin"]), [strong])

    def test_agreeing_top_contact_can_still_fail_the_combined_margin(self):
        threshold = {"score": .426, "margin": .184}
        first = {"leader": "a", "score": .528, "margin": .197, "candidate": True}
        second = {"leader": "a", "score": .442, "margin": .080, "candidate": False}
        result = confirmation(first, second, threshold)
        self.assertFalse(result["candidate"])
        self.assertEqual(result["reason"], "paired_below_threshold")

    def test_optional_repeat_preserves_missing_quality_and_declines_conflicting_scores(self):
        threshold = {"score": .426, "margin": .184}
        first = {"leader": "a", "score": .7, "margin": .3, "candidate": True}
        second = {"leader": "a", "score": .42, "margin": .12, "candidate": False}
        self.assertTrue(confirmation(first, second, threshold)["candidate"])
        self.assertEqual(confirmation(first, {"score": None}, threshold), {"candidate": True, "reason": "second_unavailable"})
        self.assertFalse(confirmation(first, dict(second, leader="b"), threshold)["candidate"])
        self.assertFalse(confirmation(dict(first, candidate=False), first, threshold)["candidate"])
