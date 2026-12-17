import json
import unittest

import numpy as np

from evaluate_3dspeaker_distance import Clip
from evaluate_voice_selection_holdout import (
    MICROPHONES, compare, compare_batch, partition, quality_order, summarize,
)
from voice_match import VOICE_DIMENSIONS


def captures(speaker, count=12):
    return [tuple(Clip(f"{speaker}-{i:02}-{device}", speaker, f"{speaker}-{i:02}", device, distance)
                  for device, distance in MICROPHONES) for i in range(count)]


def accepted(clip, weight=1, quiet=False, duration=3000):
    return dict(result="accepted", selection_weight=weight, accepted_with_quiet_confirmation=quiet,
                duration_ms=duration, device=clip.device, distance_cm=clip.distance_cm)


THRESHOLD = {"score": .8, "margin": .25}


class VoiceSelectionTest(unittest.TestCase):
    def test_prior_speakers_removed_before_assigning_roles_and_reserving_utterances(self):
        people = {speaker: captures(speaker, 17) for speaker in "dcba"}
        enrolled, probes, clips = partition(people, {"a"})
        self.assertEqual(list(enrolled), ["b", "d"])
        self.assertEqual([speaker for speaker, _ in probes], list("bbccdd"))
        self.assertEqual(len(clips), 2 * 8 + 3 * 8 * 2)
        self.assertNotIn("a", {clip.speaker for clip in clips})
        for speaker, (near, far) in probes:
            self.assertEqual([clip.utterance for clip in near], [clip.utterance for clip in far])
            self.assertTrue(all(8 <= int(clip.utterance[-2:]) < 16 for clip in near))
        self.assertEqual(len({clip.name for _, pair in probes for batch in pair for clip in batch}), 48)

    def test_bad_pairs_and_missing_gallery_rejected(self):
        people = {speaker: captures(speaker) for speaker in "abc"}
        with self.assertRaisesRegex(ValueError, "two new"):
            partition(people, {"c"})
        people["a"][1] = people["a"][0]
        with self.assertRaisesRegex(ValueError, "reused"):
            partition(people, set())
        people["a"][1] = tuple(reversed(people["a"][1]))
        with self.assertRaisesRegex(ValueError, "microphone"):
            partition(people, set())

    def test_order_prefers_normal_volume_then_weight_then_longer_then_earlier(self):
        clip = captures("a")[0][1]
        audio = {"quiet": accepted(clip, 10, True), "earlier": accepted(clip, 3),
                 "shorter": accepted(clip, 3, duration=2500), "strong": accepted(clip, 4),
                 "later": accepted(clip, 3), "rejected": {"result": "voice_sample_overlap"}}
        self.assertEqual(quality_order(audio, audio), ["strong", "earlier", "later", "shorter", "quiet"])

    def test_second_probe_can_veto_but_never_promote(self):
        left, right, weak = np.eye(3, VOICE_DIMENSIONS).tolist()
        batch = [group[1] for group in captures("a", 2)]
        first, second = (clip.name for clip in batch)
        audio = {first: accepted(batch[0]), second: accepted(batch[1], 2)}
        gallery = {"a": ("a1", "a2"), "b": ("b1", "b2")}
        vectors = {"a1": left, "a2": left, "b1": right, "b2": right, first: right, second: left}

        def choices():
            return compare_batch(batch, gallery, audio, vectors, THRESHOLD)["candidates"]

        self.assertEqual(choices(), dict(first_qualified="b", best_quality="a", same_leader=None, paired_mean=None))
        vectors[second] = weak
        self.assertIsNone(choices()["paired_mean"])
        vectors[first] = (.4 * np.array(left) + np.sqrt(.84) * np.array(weak)).tolist()
        vectors[second] = left
        self.assertEqual(choices()["same_leader"], "a")
        self.assertIsNone(choices()["paired_mean"])
        audio[first] = {"result": "voice_sample_quiet"}
        self.assertEqual(choices()["paired_mean"], "a")

    def test_counts_after_serialization_do_not_depend_on_alphabetical_score_keys(self):
        row = dict(known=False, speaker="x", quality_order=["a", "z"], first_qualified_clip="z",
                   scores={"z": {}, "a": {}}, candidates=dict(first_qualified=None, best_quality="b",
                                                              same_leader="b", paired_mean=None))
        duplicate = json.loads(json.dumps(row, sort_keys=True))
        result = summarize([row, duplicate])["unknown"]
        self.assertEqual(result["first_differs_from_best"], 2)
        self.assertEqual(result["outcomes"]["best_quality"], dict(correct=0, wrong=2, speakers_with_errors=1))

    def test_failed_enrollment_and_empty_probe_are_separate_from_unknown_scoring(self):
        enrolled, probes, clips = partition({s: captures(s) for s in "abcde"}, set())
        basis = np.eye(5, VOICE_DIMENSIONS).tolist()
        audio, vectors = {}, {}
        for clip in clips:
            if (clip.speaker == "a" and clip.device == "PC") or (clip.speaker == "b" and clip.device == "IPAD"):
                audio[clip.name] = {"result": "voice_sample_quiet"}
            else:
                audio[clip.name] = accepted(clip)
                vectors[clip.name] = basis["abcde".index(clip.speaker)]
        report = compare(enrolled, probes, audio, vectors, THRESHOLD)
        self.assertEqual(report["omitted_pairs_no_gallery"], {"a": 1})
        self.assertEqual(report["view_order"], ["IPAD/100cm", "IPHONE/300cm"])
        self.assertEqual(report["summary"]["IPAD/100cm"]["unknown"]["trials"], 2)
        self.assertEqual(report["summary"]["IPAD/100cm"]["unknown"]["no_qualified_probe"], 1)
        self.assertEqual(report["joint_best_quality_outcomes"]["unknown"]["quality_rejected -> below_candidate_cutoffs"], 1)
        diagnostics = report["zero_unknown_candidate_conflicts"]["combined"]
        self.assertEqual(diagnostics["unknown_compared"], 3)
        self.assertEqual(diagnostics["max_correct_with_shared_cutoffs"], 4)
        self.assertNotIn("embedding", json.dumps(report))
