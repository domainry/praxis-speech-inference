import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from evaluation_errors import EvaluationError
from evaluate_recordings import (compare_device_pairs, confirmation_turns, diarization, edit_distance,
                                 evaluate, load_device_pairs, normalize_text, score_turns)


def segment(start, end, speaker, text):
    return {"start_ms": start, "end_ms": end, "speaker": speaker, "text": text}


def sample(device, text="甲乙"):
    return {"device": device, "distance_cm": None, "environment": "office", "recorded_on": None,
            "participants": ["a", "b"], "segments": [segment(10, 110, "a", text), segment(110, 190, "b", "丙")]}


def trial(start, end, registered=True):
    result = {"speaker": "a", "confirmation": {"start_ms": start, "end_ms": end, "outcome": "same"}}
    if registered:
        result.update(status="registered", sample={"outcome": "same", "disjoint_from_confirmation": False},
                      model={"quality_revision": "v1"})
    else:
        result["status"] = "rejected"
    return result


class DevicePairTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "pairs.json"
        self.pairs = [{"id": "test", "left": "l", "right": "r"}]
        self.cases = {"l": sample("A"), "r": sample("B")}
        for key, case in self.cases.items():
            case["id"] = key

    def load(self):
        self.path.write_text(json.dumps({"version": 1, "pairs": self.pairs}))
        return load_device_pairs(self.path, self.cases)

    def test_offset_and_normalization_are_allowed_but_changed_content_or_timing_is_not(self):
        right = self.cases["r"]
        right["participants"].reverse()
        right["segments"][0]["text"] = "甲 乙！"
        for turn in right["segments"]:
            turn["start_ms"] += 27
            turn["end_ms"] += 27
        self.assertEqual(self.load(), self.pairs)
        for field, change in (("start_ms", 40), ("speaker", "b"), ("text", "甲")):
            with self.subTest(field=field), patch.dict(right["segments"][0], {field: change}), self.assertRaises(ValueError):
                self.load()
        for change in ({"environment": "home"}, {"recorded_on": "2026-11-02"}, {"device": "A"},
                       {"participants": ["a", "c"]}, {"segments": []}):
            with self.subTest(change=change), patch.dict(right, change), self.assertRaises(ValueError):
                self.load()
        self.cases["l"].update(distance_cm=100)
        right.update(device="A", distance_cm=300)
        self.assertEqual(self.load(), self.pairs)

    def test_pairs_cannot_be_reused_or_silently_omitted(self):
        for value in ("l", "missing", 1):
            with patch.dict(self.pairs[0], right=value), self.assertRaises(ValueError):
                self.load()
        with patch.dict(self.cases, extra=sample("C")), self.assertRaises(ValueError):
            self.load()
        self.pairs.append(dict(self.pairs[0], id="test2"))
        with self.assertRaises(ValueError):
            self.load()

    def test_global_alignment_assigns_insertion_to_next_turn_and_eof_to_last(self):
        case = self.cases["l"]
        hypothesis = [segment(10, 70, "x", "甲乙丁"), segment(60, 90, "x", "丙戊"), segment(110, 190, None, "")]
        _, mapping, _ = diarization(case["segments"], hypothesis)
        turns = score_turns(case, hypothesis, mapping, "甲乙丙", normalize_text(hypothesis), 2)
        self.assertEqual([t["character_errors"] for t in turns], [0, 2])
        self.assertEqual([t["matched_speaker_ms"] for t in turns], [80, 0])
        self.assertNotIn("甲", json.dumps(turns, ensure_ascii=False))
        with self.assertRaises(EvaluationError) as failure:
            score_turns(case, hypothesis, mapping, "甲乙丙", normalize_text(hypothesis), 3)
        self.assertEqual(failure.exception.code, "turn_edit_mismatch")

    def test_confirmation_requires_unique_majority_and_unique_attempt(self):
        turns = [segment(10, 110, "a", ""), segment(110, 180, "a", "")]
        first = trial(60, 130)
        self.assertEqual(confirmation_turns({"enrollment_trials": [first]}, turns), {1: first})
        for trials in ([trial(90, 130)], [first, trial(10, 50)], [trial(180, 200)]):
            self.assertEqual(confirmation_turns({"enrollment_trials": trials}, turns), {})

    def score(self, hypotheses):
        rows, turns = {}, {}
        for key, case in self.cases.items():
            reference = case["segments"]
            expected, actual = normalize_text(reference), hypotheses[key]
            hypothesis = [segment(10, 190, "x", actual)] if actual else []
            counts, mapping, _ = diarization(reference, hypothesis)
            errors = edit_distance(expected, actual)
            turns[key] = score_turns(case, hypothesis, mapping, expected, actual, errors)
            rows[key] = {"diarization": counts, "time": {}, "model": {"revision": "v1"},
                         "status": "succeeded", "enrollment": {},
                         "asr": {"reference_chars": len(expected), "edit_count": errors,
                                 "speaker_attributed_reference_chars": len(expected), "speaker_attributed_edit_count": errors}}
        return rows, turns

    def test_weighted_cer_preserves_no_speech_and_keeps_incomparable_trials_out(self):
        self.cases.update(l2=sample("A", "12345"), r2=sample("B", "12345"))
        self.pairs.append({"id": "test2", "left": "l2", "right": "r2"})
        rows, turns = self.score({"l": "甲乙丙", "r": "", "l2": "12345丙", "r2": "12345丙"})
        rows["r"].update(status="failed", failure_code="recorder.no_speech", model=None)
        rows["l"]["enrollment_trials"] = [trial(20, 30, False)]
        rows["l2"]["enrollment_trials"] = [trial(20, 30)]
        rows["r2"]["enrollment_trials"] = [trial(30, 50, False)]
        report = compare_device_pairs(self.pairs, self.cases, rows, turns, False)
        group, = report["groups"]
        self.assertEqual(group["delta_right_minus_left"]["cer"], 3 / 9)
        self.assertEqual(group["delta_right_minus_left"]["failures"], 1)
        self.assertIsNone(group["delta_right_minus_left"]["overlap_recall"])
        self.assertIsNone(group["left"]["distance_cm"])
        self.assertEqual(group["utterances"]["left_fewer_errors"], 2)
        self.assertEqual(group["left"]["paired_trials"], 1)
        self.assertEqual(group["left"]["unpaired_trials"], 1)
        self.assertEqual(group["delta_right_minus_left"]["enrollment_usable_rate"], -1)
        self.cases["r2"]["distance_cm"] = 300
        report = compare_device_pairs(self.pairs, self.cases, rows, turns, False)
        self.assertEqual(len(report["groups"]), 2)
        self.assertIsNone(report["groups"][0]["delta_right_minus_left"]["enrollment_usable_rate"])

    def test_incompatible_versions_galleries_and_service_failures_are_rejected(self):
        rows, turns = self.score({"l": "甲", "r": "甲"})
        for row in rows.values():
            row.update(enrollment_trials=[trial(20, 30)], voice_gallery_sha256="a" * 64)
        other = deepcopy(rows["r"]["enrollment_trials"])
        other[0]["model"]["quality_revision"] = "v2"
        for change in ({"status": "failed", "failure_code": "timeout"}, {"model": {"revision": "v2"}},
                       {"voice_gallery_sha256": "b" * 64}, {"enrollment_trials": other}):
            with self.subTest(change=change), patch.dict(rows["r"], change), self.assertRaises(ValueError):
                compare_device_pairs(self.pairs, self.cases, rows, turns, False)

    def test_device_mode_requires_original_audio_and_server_first_chunk(self):
        self.load()
        bindings = {"recordings": {"l": {}, "r": {}}}
        with (patch("evaluate_recordings.load_inputs", return_value=(self.cases, bindings, "digest", None, None)),
              patch("evaluate_recordings.corpus_coverage", return_value={"supported_cases": {"long-session": []}}),
              patch("evaluate_recordings.read_snapshot"), patch("evaluate_recordings.configured_audio_root", return_value="root"),
              patch("evaluate_recordings.read_recording", side_effect=ValueError("missing receipt")) as read):
            with self.assertRaisesRegex(ValueError, "missing receipt"):
                evaluate(None, None, None, diagnostic=True, device_pairs=self.path)
            self.assertEqual(read.call_args.kwargs["audio_root"], "root")
            self.assertTrue(read.call_args.kwargs["require_upload_receipt"])
