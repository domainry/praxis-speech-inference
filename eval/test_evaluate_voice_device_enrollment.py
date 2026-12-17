import unittest

import numpy as np

from evaluate_3dspeaker_distance import Clip
from evaluate_voice_device_enrollment import check_reselection, compare, decision, galleries, plan, selected_clips
from voice_match import VOICE_DIMENSIONS


def rows(speaker, count=12):
    return [tuple(Clip(f"{speaker}-{index}-{device}", speaker, f"{speaker}-{index}", device, cm)
                  for device, cm in (("PC", 20), ("ANDROID", 150), ("RP", 350))) for index in range(count)]


def fixture():
    planned = plan({s: rows(s, 10) for s in "edcba"}, independent=True)
    clips = selected_clips({"independent": planned})
    audio = {clip.name: {"duration_ms": 3000, "accepted_with_quiet_confirmation": False,
                         "selection_weight": 2, "result": "accepted"} for clip in clips}
    return *planned, audio


class DeviceEnrollmentTest(unittest.TestCase):
    def test_independent_group_keeps_one_probe_per_person_including_partial_groups(self):
        blocks, probes, audio = fixture()
        self.assertEqual(list(blocks), ["a", "c", "e"])
        self.assertEqual([person for person, _ in probes], list("abcde"))
        for person, groups in probes:
            self.assertEqual([group[0].utterance for group in groups], [f"{person}-8", f"{person}-9"])
        self.assertEqual(len(audio), 3 * (4 + 3 * 4) + 5 * (2 * 2))
        _, extended = plan({s: rows(s, 20) for s in "abc"}, independent=True)
        self.assertEqual([len(batch) for _, batch in extended], [4, 4, 4])
        duplicate = rows("a")
        duplicate[-1] = duplicate[0]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            plan({"a": duplicate}, independent=True)

    def test_second_utterance_can_change_but_control_uses_the_same_words(self):
        blocks, _, audio = fixture()
        audio["a-6-ANDROID"]["selection_weight"] = 3
        result = galleries(blocks, audio, 1)
        self.assertEqual(result["one_pc"]["a"], ["a-0-PC"])
        self.assertEqual(result["two_pc"]["a"], ["a-0-PC", "a-4-PC"])
        self.assertEqual(result["pc_and_target"]["a"], ["a-0-PC", "a-6-ANDROID"])
        self.assertEqual(result["pc_and_other"]["a"], ["a-0-PC", "a-4-RP"])
        self.assertEqual(result["same_utterance_control"]["a"], ["a-0-PC", "a-4-ANDROID"])
        for i in range(4, 8):
            audio[f"a-{i}-ANDROID"]["result"] = "voice_sample_quiet"
        result = galleries(blocks, audio, 1)
        self.assertEqual(result["pc_and_target"]["a"], result["one_pc"]["a"])
        self.assertEqual(result["same_utterance_control"]["a"], result["two_pc"]["a"])

    def test_missed_initial_enrollments_and_rejected_probes_are_separate(self):
        blocks, probes, audio = fixture()
        for i in range(4):
            audio[f"a-{i}-PC"]["result"] = "voice_sample_overlap"
        for i in (8, 9):
            audio[f"b-{i}-RP"]["result"] = "voice_sample_quiet"
        basis = np.eye(5, VOICE_DIMENSIONS).tolist()
        vectors = {name: basis["abcde".index(name[0])] for name, row in audio.items() if row["result"] == "accepted"}
        result = compare(blocks, probes, audio, vectors, {"score": .6, "margin": .1})
        self.assertEqual(result["views"]["RP/350cm"]["omitted_trials_no_initial_enrollment"], {"a": 1})
        for setting in result["summary"]["RP/350cm"].values():
            self.assertEqual(setting["contacts"], 2)
            self.assertEqual(setting["known"]["correct"], 2)
            self.assertEqual(setting["unknown"]["trials"], 2)
            self.assertEqual(setting["unknown"]["quality_rejected"], 1)
            self.assertEqual(setting["unknown"]["below_cutoffs"], 1)

    def test_runner_up_must_be_a_different_person_even_with_multiple_devices(self):
        a, b = np.eye(2, VOICE_DIMENSIONS).tolist()
        vectors = {"probe": a, "pc": a, "phone": a, "other": b}
        result = decision("probe", {"person": ["pc", "phone"], "someone": ["other"]},
                          vectors, {"score": .8, "margin": .5})
        self.assertTrue(result["candidate"])
        self.assertEqual(result["margin"], 1)
        self.assertFalse(result["single_source_lead"])

    def test_single_leading_recording_does_not_change_the_decision(self):
        a, b = np.eye(2, VOICE_DIMENSIONS).tolist()
        vectors = {"probe": a, "best": a, "low": b, "other": b}
        for refs, warned in ((["best"], False), (["best", "best"], False),
                             (["best", "low"], True), (["low", "best"], True)):
            with self.subTest(refs=refs):
                result = decision("probe", {"a": refs, "b": ["other"]}, vectors, {"score": .8, "margin": .5})
                self.assertTrue(result["candidate"])
                self.assertEqual(result["single_source_lead"], warned)
        tied = decision("probe", {"a": ["best", "low"], "b": ["best"]}, vectors, {"score": .8, "margin": .5})
        self.assertFalse(tied["single_source_lead"])

    def test_reselection_can_only_change_quality(self):
        row = dict(speaker="a", utterance="u", device="PC", distance_cm=20, duration_ms=3000,
                   source_sha256="src", wav_sha256="wav", result="accepted")
        version = ("cam++", "revision", "new-quality")
        cutoff = {"score": .6, "margin": .1}
        baseline = dict(audio={"clip": row}, previous_sha256="holdout", candidate_cutoffs=cutoff,
                        version=["cam++", "revision", "old-quality"])
        current = {"clip": dict(row, result="voice_sample_quiet")}
        change = check_reselection(baseline, current, version, "holdout", cutoff)
        self.assertEqual(change["changed_quality_results"], 1)
        for field in ("speaker", "utterance", "device", "distance_cm", "duration_ms", "source_sha256", "wav_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_reselection(baseline, {"clip": {**row, field: "other"}}, version, "holdout", cutoff)
        with self.assertRaises(ValueError):
            check_reselection(baseline, current, ("cam++", "changed", "quality"), "holdout", cutoff)
        with self.assertRaises(ValueError):
            check_reselection(baseline, current, version, "holdout", {**cutoff, "margin": 0})
        with self.assertRaises(ValueError):
            check_reselection(baseline, {}, version, "holdout", cutoff)
