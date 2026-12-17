import base64
import contextlib
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
import wave
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import calibrate_voiceprints as calibration
from evaluation_errors import EvaluationError


LIMITS = {
    "min_cases_per_group": 1,
    "min_correct_candidate_rate": 1,
    "max_false_candidate_rate": 0,
    "max_known_rejection_rate": 0,
    "min_unknown_rejection_rate": 1,
}


def unit(axis):
    vector = [0.0] * 192
    vector[axis] = 1.0
    return vector


class VoiceCalibrationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "manifest.json"
        self.reference = self.root / "reference.json"
        self.profile = self.root / "profile.json"

    def fixture(self, registered=("a", "b")):
        rows = []
        for day, (split, people) in enumerate((
            ("enrollment", registered),
            ("calibration", (*registered, "unknown-calibration")),
            ("validation", (*registered, "unknown-validation")),
        ), 1):
            for person in people:
                for distance in (100,) if split == "enrollment" else (100, 300):
                    name = f"{split}-{person}-{distance}"
                    rows.append({
                        "id": name, "speaker": person, "session": name, "date": f"2026-01-0{day}",
                        "distance_cm": distance, "environment": "fixture",
                        "device": "fixture", "consent_ref": "synthetic", "split": split, "recording": f"{name}.wav",
                        "runtime": {"recording_id": f"rec_{len(rows) + 1:032x}", "segment_id": "rec_" + "a" * 32,
                                    **({"enrollment_id": "rec_" + "b" * 32} if split == "enrollment" else {})},
                    })
        return {"version": 1, "limits": LIMITS, "cases": rows}

    def test_collection_plan_reuses_manifest_metadata_without_audio_or_profile(self):
        data = self.fixture(("a", "b", "c"))
        del data["limits"]
        for row in data["cases"]:
            for field in ("consent_ref", "recording", "runtime"):
                del row[field]
        self.manifest.write_text(json.dumps(data))
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["calibrate", str(self.manifest), "--check-plan"]),
            patch.object(calibration, "evaluate_cases", side_effect=AssertionError("Collection plan must not run inference")),
            patch.object(calibration, "read_snapshot", side_effect=AssertionError("Collection plan must not use PostgreSQL")),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(calibration.main(), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["status"], "collection_plan_valid")
        self.assertEqual(report["enrollment_people"], 3)
        self.assertFalse(report["limits_configured"])
        self.assertEqual(report["splits"]["validation"]["planned_dates"], ["2026-01-03"])
        self.assertEqual(report["splits"]["validation"]["by_device_distance"], [
            {"device": "fixture", "distance_cm": 100, "known": 3, "unknown": 1},
            {"device": "fixture", "distance_cm": 300, "known": 3, "unknown": 1},
        ])
        self.assertNotIn("profile", report)
        self.assertFalse(self.profile.exists())
        with self.assertRaisesRegex(ValueError, "样本的字段无效"):
            calibration.run(self.manifest, diagnostic=False)

    def test_collection_plan_requires_full_product_coverage(self):
        def check(data):
            self.manifest.write_text(json.dumps(data))
            return calibration.check_plan(self.manifest)

        with self.assertRaisesRegex(ValueError, "至少 3 位登记人物"):
            check(self.fixture())
        data = self.fixture(("a", "b", "c"))
        self.assertTrue(check(data)["limits_configured"])
        data["limits"] = {**LIMITS, "min_cases_per_group": 2}
        with self.assertRaisesRegex(ValueError, "各自|分别达到最少次数"):
            check(data)
        data["limits"] = LIMITS
        for row in data["cases"]:
            if row["distance_cm"] == 300:
                row["distance_cm"] = 200
        with self.assertRaises(EvaluationError) as failure:
            check(data)
        self.assertEqual(failure.exception.code, "missing_pickup_distance")
        data = self.fixture(("a", "b", "c"))
        for row in data["cases"]:
            if row["speaker"] == "unknown-validation":
                row["speaker"] = "unknown-calibration"
        with self.assertRaisesRegex(ValueError, "未知说话人须在标定组与验收组分开"):
            check(data)

    def test_checks_independent_product_recordings_without_using_audio_or_inference(self):
        directory = Path(__file__).resolve().parents[1] / "data/verification/voice-collection-plan"
        calibration_path = directory / "macbook-plan.example.json"
        acceptance_path = directory / "macbook-acceptance-plan.example.json"
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["calibrate", str(calibration_path), "--check-plan", "--acceptance-plan", str(acceptance_path)]),
            patch.object(calibration, "evaluate_cases", side_effect=AssertionError("Plan must not run inference")),
            patch.object(calibration, "read_snapshot", side_effect=AssertionError("Plan must not use PostgreSQL")),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(calibration.main(), 0)
        report = json.loads(output.getvalue())["acceptance_plan"]
        self.assertEqual(report["planned_recordings"], 4)
        self.assertEqual(report["registered_people_with_later_recording"], 3)
        self.assertEqual(report["planned_distances_cm"], [100, 300])
        self.assertEqual(report["long_gap_trials"], [{"recording": "product-long-office", "speaker": "person-a"}])
        self.assertEqual(report["planned_identity_trials_by_device_distance"], [
            {"device": "MacBook", "distance_cm": 100, "known": 4, "unknown": 0},
            {"device": "MacBook", "distance_cm": 300, "known": 3, "unknown": 1},
        ])
        self.assertFalse(self.profile.exists())

        def check(change):
            plan = json.loads(acceptance_path.read_bytes())
            change(plan["recordings"])
            path = self.root / "acceptance-plan.json"
            path.write_text(json.dumps(plan))
            return calibration.check_plan(calibration_path, path)

        for name in ("enrollment-100cm", "calibration-300cm", "validation-100cm", "product-three-turns"):
            with self.subTest(reused=name), self.assertRaisesRegex(ValueError, "场次重复"):
                check(lambda rows: rows[0].update(id=name))
        with self.assertRaisesRegex(ValueError, "最后一次登记录音之后"):
            check(lambda rows: rows[0].update(date="2027-01-04"))
        with self.assertRaisesRegex(ValueError, "须分别录制"):
            check(lambda rows: rows[1]["scenarios"].append("three-overlap"))
        with self.assertRaisesRegex(ValueError, "30～60 分钟"):
            check(lambda rows: rows[2].update(planned_minutes=20))
        with self.assertRaisesRegex(ValueError, "未登记的新人员"):
            check(lambda rows: rows[3].update(participants=["person-b"]))
        with self.assertRaisesRegex(ValueError, "不同窗口再次发言"):
            check(lambda rows: rows[2].pop("long_gap_speaker"))
        with self.assertRaises(EvaluationError) as failure:
            check(lambda rows: rows[2]["scenarios"].remove("office-noise"))
        self.assertEqual(failure.exception.code, "missing_scenarios")
        self.assertEqual(failure.exception.context["scenarios"], "office noise")
        with self.assertRaises(EvaluationError) as failure:
            check(lambda rows: rows[3].update(device="Clip"))
        self.assertEqual(failure.exception.code, "uncalibrated_condition")
        self.assertEqual(failure.exception.context["device"], "Clip")
        self.assertEqual(failure.exception.context["distance"], "300 cm")

    def test_product_plan_requires_both_pickup_distances_on_each_calibrated_device(self):
        examples = Path(__file__).resolve().parents[1] / "data/verification/voice-collection-plan"
        calibration_plan = json.loads((examples / "macbook-plan.example.json").read_bytes())
        calibration_plan["cases"].extend([
            {**row, "id": row["id"] + "-clip", "session": row["session"] + "-clip", "device": "Clip"}
            for row in calibration_plan["cases"] if row["split"] != "enrollment"
        ])
        self.manifest.write_text(json.dumps(calibration_plan))
        product_plan = json.loads((examples / "macbook-acceptance-plan.example.json").read_bytes())
        product_plan["recordings"].extend([
            {**row, "id": row["id"] + "-clip", "device": "Clip"} for row in product_plan["recordings"]
        ])
        plan_path = self.root / "two-device-plan.json"
        plan_path.write_text(json.dumps(product_plan))
        report = calibration.check_plan(self.manifest, plan_path)["acceptance_plan"]
        self.assertEqual(report["planned_recordings"], 8)
        self.assertEqual({(row["device"], row["distance_cm"]) for row in report["planned_identity_trials_by_device_distance"]},
                         {("MacBook", 100), ("MacBook", 300), ("Clip", 100), ("Clip", 300)})
        product_plan["recordings"] = [row for row in product_plan["recordings"] if row["device"] != "Clip" or row["distance_cm"] != 300]
        plan_path.write_text(json.dumps(product_plan))
        with self.assertRaises(EvaluationError) as failure:
            calibration.check_plan(self.manifest, plan_path)
        self.assertEqual(failure.exception.code, "missing_pickup_distance")
        self.assertEqual(failure.exception.context["device"], "Clip")
        self.assertEqual(failure.exception.context["missing"], "300 cm")

    def test_product_collection_plan_checks_configured_identity_sample_counts_by_condition(self):
        examples = Path(__file__).resolve().parents[1] / "data/verification/voice-collection-plan"
        data = json.loads((examples / "macbook-plan.example.json").read_bytes())
        data["limits"] = {**LIMITS, "min_cases_per_group": 2}
        extra_trials = [{**row, "id": row["id"] + "-extra", "speaker": row["speaker"] + "-extra"}
                        for row in data["cases"] if row["speaker"].startswith("unknown-")]
        data["cases"].extend(extra_trials)
        self.manifest.write_text(json.dumps(data))
        plan = json.loads((examples / "macbook-acceptance-plan.example.json").read_bytes())
        path = self.root / "product-plan.json"

        def check():
            path.write_text(json.dumps(plan))
            return calibration.check_plan(self.manifest, path)["acceptance_plan"]

        with self.assertRaisesRegex(ValueError, r"MacBook（300 厘米）仅安排了 1 次未知人物试验，要求至少 2 次"):
            check()
        extra_recording = {**plan["recordings"][-1], "id": "product-unknown-e-repeat", "distance_cm": 100}
        plan["recordings"].append(extra_recording)
        with self.assertRaisesRegex(ValueError, "MacBook（100 厘米）仅安排了 1 次未知人物试验"):
            check()
        extra_recording["distance_cm"] = 300
        self.assertEqual(check()["planned_identity_trials_by_device_distance"], [
            {"device": "MacBook", "distance_cm": 100, "known": 4, "unknown": 0},
            {"device": "MacBook", "distance_cm": 300, "known": 3, "unknown": 2},
        ])

    def write_formal_inputs(self, data):
        self.manifest.write_text(json.dumps(data))
        self.reference.write_text(json.dumps({
            "version": 1,
            "time_zone": data.get("time_zone", "UTC"),
            "cases": [{
                "id": row["id"], "source_sha256": hashlib.sha256(row["id"].encode()).hexdigest(),
                "duration_ms": 3000, "recorded_on": row["date"], "scenarios": ["single"],
                "environment": row["environment"], "device": row["device"], "distance_cm": row["distance_cm"],
                "participants": {row["speaker"]: row["consent_ref"]},
                "segments": [{"start_ms": 0, "end_ms": 3000, "speaker": row["speaker"], "text": "fixture"}],
            } for row in data["cases"]],
        }))

    def command(self, vectors, data=None):
        self.write_formal_inputs(self.fixture() if data is None else data)
        output = io.StringIO()

        def vector(case):
            for key in ((case.speaker, case.device, case.distance_cm), (case.speaker, case.distance_cm), case.speaker):
                if key in vectors:
                    return vectors[key]
            raise KeyError(case.speaker)

        def measured(groups, _raw, references):
            self.assertIsNotNone(references)
            samples = {}
            for split, cases in groups.items():
                samples[split] = []
                for case in cases:
                    evidence = None
                    if split == "enrollment":
                        evidence = calibration.EnrollmentEvidence("execution-" + case.speaker, "contact-" + case.speaker,
                                                                  (0, 3000), "embedding-" + case.speaker, ("cam", "revision", "quality"))
                    resolved = replace(case, wav_sha256=hashlib.sha256(case.session.encode()).digest(), enrollment_evidence=evidence)
                    samples[split].append((resolved, vector(case)))
            return samples, ("cam", "revision", "quality"), "ab" * 32

        with patch.object(sys, "argv", ["calibrate", str(self.manifest), "--reference-corpus", str(self.reference),
                                       "--profile", str(self.profile)]):
            with patch.object(calibration, "evaluate_cases", measured), contextlib.redirect_stdout(output):
                status = calibration.main()
        return status, json.loads(output.getvalue())

    def test_exports_profile_only_after_held_out_cases_pass(self):
        status, report = self.command({"a": unit(0), "b": unit(1), "unknown-calibration": unit(2), "unknown-validation": unit(3)})
        self.assertEqual(status, 0)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["validation"]["rates"]["unknown_rejection_rate"], 1)
        self.assertEqual(report["selected_voice_verified"], {"enrollment": 2, "calibration": 6, "validation": 6})
        self.assertRegex(report["reference_corpus_sha256"], r"^[0-9a-f]{64}$")
        for split in ("calibration", "validation"):
            self.assertEqual(report[f"{split}_wav_sha256"], sorted({
                hashlib.sha256(case["session"].encode()).hexdigest() for case in self.fixture()["cases"] if case["split"] == split
            }))
        entries = [f'"{row["runtime"]["enrollment_id"]}":"embedding-{row["speaker"]}":"contact-{row["speaker"]}"\n'
                   for row in self.fixture()["cases"] if row["split"] == "enrollment"]
        self.assertEqual(report["enrollment_gallery_sha256"], hashlib.sha256("".join(sorted(entries)).encode()).hexdigest())
        self.assertFalse(report["validation"]["failed_distances_cm"])
        self.assertEqual(json.loads(self.profile.read_text()), report["profile"])
        self.assertEqual(report["profile"]["quality_version"], report["quality_version"])
        self.assertLess(report["profile"]["review_threshold"], report["profile"]["candidate_threshold"])
        with self.assertRaises(FileExistsError):
            calibration.write_profile(self.profile, {})
        self.assertEqual(json.loads(self.profile.read_text()), report["profile"])

    def test_formal_calibration_requires_independent_reference(self):
        self.manifest.write_text(json.dumps(self.fixture()))
        with (
            patch.object(calibration, "evaluate_cases") as evaluate,
            self.assertRaisesRegex(ValueError, "reference-corpus"),
        ):
            calibration.run(self.manifest, diagnostic=False)
        evaluate.assert_not_called()
        self.assertFalse(self.profile.exists())

    def test_uses_selected_match_receipt_when_one_segment_has_two_windows(self):
        segment = "rec_" + "a" * 32
        windows = [{"segment_id": segment, "start_ms": start, "end_ms": end}
                   for start, end in ((0, 3000), (3000, 6000))]
        row = {"scored": True, "probe_segment": segment, "probe_candidates": json.dumps(windows),
               "source_enrollment": "rec_" + "b" * 32, "contact": "rec_" + "c" * 32,
               "finished_at": 1, "operation_id": "operation", "gallery_sha256": "f" * 64,
               "speaker_model_id": "cam", "speaker_model_revision": "revision"}
        row["selection_sha256"] = calibration.selection_digest(row, (3000, 6000))
        source = {"duration_ms": 6000}
        with patch.object(calibration, "read_match_record", return_value=row):
            self.assertEqual(calibration.read_match_probes(None, None, source), ((0, 3000), (3000, 6000)))
            match = calibration.read_selected_match(None, None, source)
            self.assertEqual(match.selected, (3000, 6000))
            row["probe_candidates"] = json.dumps(windows[:1])
            with self.assertRaisesRegex(ValueError, "实际比对片段与自动选段完成回执不符"):
                calibration.read_selected_match(None, None, source)

    def test_formal_calibration_rejects_failed_comparisons_except_sample_quality(self):
        row = {"scored": False, "failure_code": "recorder.voice_sample_low_quality"}
        with patch.object(calibration, "read_match_record", return_value=row):
            self.assertIsNone(calibration.read_selected_match(None, None, {}))
            row["failure_code"] = "recorder.voice_gallery_empty"
            with self.assertRaisesRegex(ValueError, "自动声纹比对未完成有效打分"):
                calibration.read_selected_match(None, None, {})

    def test_reference_is_bound_to_original_audio_location_and_consent(self):
        case = calibration.Case("a", "session", datetime(2026, 1, 1).toordinal(), 100, "validation",
                                device="MacBook", environment="office", consent_ref="consent-a")
        source = {"source_sha256": "a" * 64, "duration_ms": 6000}
        segments = [{"speaker": "a", "start_ms": 0, "end_ms": 3000}]
        reference = {"duration_ms": 6000, "recorded_on": "2026-01-01", "device": "MacBook", "environment": "office",
                     "distance_cm": 100, "participants": {"a": "consent-a"}, "segments": segments}
        corpus = calibration.ReferenceCorpus({source["source_sha256"]: reference}, "b" * 64)
        self.assertEqual(calibration.reference_segments_for(case, source, corpus), tuple(segments))
        with self.assertRaisesRegex(ValueError, "原文件指纹"):
            calibration.reference_segments_for(case, {**source, "source_sha256": "c" * 64}, corpus)
        with self.assertRaisesRegex(ValueError, "设备或环境"):
            calibration.reference_segments_for(replace(case, distance_cm=300), source, corpus)
        with self.assertRaisesRegex(ValueError, "授权"):
            calibration.reference_segments_for(replace(case, consent_ref="consent-b"), source, corpus)

    def test_reference_verifies_the_selected_probe_without_reselecting_a_cleaner_one(self):
        recording = self.root / "context.wav"
        recording.write_bytes(calibration.pack_wave(b"\x01\x00" * 48000 + b"\x02\x00" * 48000))
        case = calibration.Case("a", "session", 1, 100, "validation", recording=recording,
                                probes=((0, 3000), (3000, 6000)))
        assessments = [calibration.VoiceAssessment(("cam", "revision", "quality"), weight, unit(0))
                       for weight in (1.0, 2.0)]
        clean = {"speaker": "a", "start_ms": 0, "end_ms": 3000}
        chosen = {"speaker": "a", "start_ms": 3000, "end_ms": 6000}
        additional = {"speaker": "b", "start_ms": 3600, "end_ms": 4200}
        for reference, message in (
            ((clean, chosen), None),
            ((clean, {**chosen, "speaker": "b"}), "与预期说话人不同"),
            ((clean, chosen, additional), "含重叠发言"),
            ((clean, {**chosen, "end_ms": 3600}, additional), "含先后发言的不同说话人"),
            ((clean, {**chosen, "end_ms": 3600}), "人工发言证据不足"),
        ):
            with self.subTest(message=message), patch.object(calibration, "extract_with_outcome", side_effect=assessments) as extract:
                groups = {"validation": [replace(case, reference_segments=reference)]}
                if message:
                    with self.assertRaisesRegex(ValueError, f"3000–6000 毫秒{message}"):
                        calibration.evaluate_cases(groups, b"manifest")
                else:
                    samples, _, _ = calibration.evaluate_cases(groups, b"manifest")
                    self.assertEqual(samples["validation"][0][1], unit(0))
                self.assertEqual(extract.call_count, 2)

    def test_holdout_false_match_cannot_change_or_publish_cutoffs(self):
        status, report = self.command({"a": unit(0), "b": unit(1), "unknown-calibration": unit(2), "unknown-validation": unit(0)})
        self.assertEqual(status, 1)
        self.assertEqual(report["status"], "validation_failed")
        self.assertEqual(report["validation"]["rates"]["unknown_false_candidate_rate"], 1)
        self.assertNotIn("profile", report)
        self.assertFalse(self.profile.exists())
        conflicts = report["validation"]["zero_unknown_candidate_conflicts"]
        self.assertGreater(conflicts["known_samples_blocked"], 0)
        self.assertEqual(conflicts["example"]["unknown"]["score"], conflicts["example"]["known"]["score"])
        combined = report["zero_unknown_candidate_conflicts_across_splits"]
        self.assertGreater(combined["correct_top_rank_compared"], conflicts["correct_top_rank_compared"])
        self.assertGreaterEqual(combined["known_samples_blocked"], conflicts["known_samples_blocked"])

    def test_zero_unknown_conflicts_require_both_score_and_gap(self):
        def trial(known, score, gap, session, correct=True):
            return calibration.Trial(known, known and correct, score, gap, 100, session=session)

        trials = [trial(True, .411, .012, "known-weak"), trial(True, .434, .218, "known-tie"),
                  trial(True, .402, .240, "known-gap"), trial(True, .470, .120, "known-score"),
                  trial(True, .233, .030, "wrong-first", correct=False),
                  trial(True, None, None, "unscored"), trial(False, .434, .218, "unknown"),
                  trial(False, .390, .280, "unknown-gap"), trial(False, .900, None, "unknown-no-gap")]
        report = calibration.zero_unknown_candidate_conflicts(trials)
        self.assertEqual(report["correct_top_rank_compared"], 4)
        self.assertEqual(report["unknown_compared"], 2)
        self.assertEqual(report["known_samples_blocked"], 2)
        self.assertEqual(report["example"]["known"]["session"], "known-tie")
        self.assertEqual(report["example"]["unknown"]["session"], "unknown")

    def test_shared_thresholds_can_lose_a_known_sample_without_a_dominating_unknown(self):
        # The unknown is below the first score and below the second margin.
        # Accepting both known speakers would nevertheless also accept it.
        trials = [calibration.Trial(True, True, .75, .10, 100),
                  calibration.Trial(True, True, .50, .30, 300),
                  calibration.Trial(False, False, .60, .20, 300)]
        for order in (trials, reversed(trials)):
            result = calibration.zero_unknown_candidate_conflicts(order)
            self.assertEqual(result["known_samples_blocked"], 0)
            self.assertEqual(result["max_correct_with_shared_cutoffs"], 1)
            self.assertEqual(result["min_correct_lost_with_shared_cutoffs"], 1)

    def test_shared_threshold_bounds_match_exhaustive_search_with_ties(self):
        from itertools import combinations

        points = ((.5, 0), (.5, .1), (.6, .1), (.6, .2), (.7, .2), (1, .3))
        for unknown in combinations(points, 2):
            for known in combinations(points, 3):
                trials = [calibration.Trial(True, True, score, gap, 100) for score, gap in known]
                trials.extend(calibration.Trial(False, False, score, gap, 300) for score, gap in unknown)
                result = calibration.zero_unknown_candidate_conflicts(trials)
                feasible = [sum(s >= score and g >= gap for s, g in known)
                            for score, _ in known for _, gap in known if gap > 0
                            and not any(s >= score and g >= gap for s, g in unknown)]
                self.assertEqual(result["max_correct_with_shared_cutoffs"], max(feasible, default=0))

    def test_bad_far_distance_blocks_export_even_when_totals_pass(self):
        data = self.fixture()
        data["limits"] = {**LIMITS, "max_false_candidate_rate": .5, "min_unknown_rejection_rate": .5}
        status, report = self.command({
            "a": unit(0), "b": unit(1), "unknown-calibration": unit(2), "unknown-validation": unit(3),
            ("unknown-validation", 300): unit(0),
        }, data)
        self.assertEqual(status, 1)
        self.assertEqual(report["status"], "validation_failed")
        self.assertTrue(calibration.passes(report["validation"]["totals"], data["limits"]))
        self.assertEqual(report["validation"]["failed_distances_cm"], [300])
        self.assertFalse(self.profile.exists())

    def two_devices(self):
        data = self.fixture()
        data["limits"] = {**LIMITS, "max_false_candidate_rate": .5, "min_unknown_rejection_rate": .5}
        probes = [case for case in data["cases"] if case["split"] != "enrollment"]
        for index, case in enumerate(probes, len(data["cases"]) + 1):
            name = case["session"] + "-phone"
            data["cases"].append({**case, "id": name, "session": name, "recording": name + ".wav",
                                  "device": "phone", "environment": "office",
                                  "runtime": {**case["runtime"], "recording_id": f"rec_{index:032x}"}})
        return data

    def test_bad_device_distance_blocks_profile_even_when_pooled_distance_passes(self):
        vectors = {"a": unit(0), "b": unit(1), "unknown-calibration": unit(2), "unknown-validation": unit(3)}
        for split in ("calibration", "validation"):
            with self.subTest(split=split):
                status, report = self.command({**vectors, ("unknown-" + split, "phone", 300): unit(0)}, self.two_devices())
                self.assertEqual(status, 1)
                self.assertEqual(report["status"], split + "_failed")
                self.assertFalse(self.profile.exists())
                if split == "validation":
                    self.assertFalse(report["validation"]["failed_distances_cm"])
                    self.assertEqual(report["validation"]["failed_device_distances"], [{"device": "phone", "distance_cm": 300}])
                    self.assertEqual(report["validation"]["by_environment"]["office"]["unknown"]["false_candidate"], 1)
        status, report = self.command(vectors, self.two_devices())
        self.assertEqual(status, 0)
        self.assertEqual(len(report["validation"]["by_device_distance"]), 4)
        self.assertFalse(report["validation"]["failed_device_distances"])
        self.assertTrue(self.profile.exists())

    def test_both_splits_need_known_and_unknown_coverage_for_each_device_distance(self):
        data = self.two_devices()
        data["cases"] = [case for case in data["cases"] if not (
            case["split"] == "validation" and case["device"] == "phone" and case["distance_cm"] == 300
        )]
        self.manifest.write_text(json.dumps(data))
        cases, limits, _ = calibration.manifest(self.manifest, diagnostic=False)
        with self.assertRaisesRegex(ValueError, "相同的设备与拾音距离组合"):
            calibration.partition(cases, limits)
        data = self.two_devices()
        data["cases"] = [case for case in data["cases"] if not (
            case["speaker"] == "unknown-validation" and case["device"] == "phone" and case["distance_cm"] == 300
        )]
        self.manifest.write_text(json.dumps(data))
        cases, limits, _ = calibration.manifest(self.manifest, diagnostic=False)
        with self.assertRaisesRegex(ValueError, "phone 300 厘米组"):
            calibration.partition(cases, limits)

    def test_distances_need_both_identity_groups_on_both_splits(self):
        data = self.fixture()
        missing = next(row for row in data["cases"] if row["speaker"] == "unknown-calibration" and row["distance_cm"] == 300)
        data["cases"].remove(missing)
        self.manifest.write_text(json.dumps(data))
        cases, limits, _ = calibration.manifest(self.manifest, diagnostic=False)
        with self.assertRaisesRegex(ValueError, "300 厘米组"):
            calibration.partition(cases, limits)
        for row in data["cases"]:
            if row["split"] == "validation" and row["distance_cm"] == 300:
                row["distance_cm"] = 250
        self.manifest.write_text(json.dumps(data))
        cases, limits, _ = calibration.manifest(self.manifest, diagnostic=False)
        with self.assertRaisesRegex(ValueError, "相同的至少两个"):
            calibration.partition(cases, limits)

    def test_rejects_session_reuse_between_calibration_and_holdout(self):
        data = self.fixture()
        rows = [case for case in data["cases"] if case["speaker"] == "a"]
        rows[-1]["session"] = next(row["session"] for row in rows if row["split"] == "calibration")
        self.manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "跨组"):
            calibration.manifest(self.manifest, diagnostic=False)

    def test_diagnostic_accepts_relative_days_and_unrecorded_distance_without_exporting(self):
        data = self.fixture()
        days = {"enrollment": 0, "calibration": 7, "validation": 14}
        for row in data["cases"]:
            del row["date"]
            del row["consent_ref"]
            del row["runtime"]
            row["clips"] = [row.pop("recording")]
            row["source_ref"] = "public-dataset"
            row["day_index"] = days[row["split"]]
            row["distance_cm"] = None
        self.manifest.write_text(json.dumps(data))

        def measured(groups, _raw, references):
            self.assertIsNone(references)
            vectors = {"a": unit(0), "b": unit(1), "unknown-calibration": unit(2), "unknown-validation": unit(3)}
            return ({split: [(case, vectors[case.speaker]) for case in cases] for split, cases in groups.items()},
                    ("cam", "revision", "quality"), "ab" * 32)

        with patch.object(calibration, "evaluate_cases", measured):
            report = calibration.run(self.manifest, diagnostic=True)
        self.assertEqual(report["status"], "diagnostic")
        self.assertEqual(report["validation"]["by_days_since_latest_enrollment"][14]["correct_top_rank"], 4)
        self.assertFalse(report["validation"]["by_distance_cm"])
        self.assertEqual(report["validation"]["distance_unrecorded"]["unknown"]["total"], 2)
        self.assertEqual(report["validation"]["top_score_ranges"]["unknown"]["max"], 0)
        self.assertNotIn("profile", report)
        with self.assertRaisesRegex(ValueError, "只适用于诊断"):
            calibration.run(self.manifest, diagnostic=False)

    def test_formal_calibration_rejects_isolated_clips(self):
        data = self.fixture()
        row = data["cases"][0]
        del row["runtime"]
        row["clips"] = [row.pop("recording")]
        self.manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "须提供原录音"):
            calibration.manifest(self.manifest, diagnostic=False)

    def test_formal_calibration_requires_automatic_probe_evidence(self):
        data = self.fixture()
        row = data["cases"][0]
        recorded = row.pop("runtime")
        row["probes"] = [{"start_ms": 1000, "end_ms": 3600}]
        self.manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "自动选段"):
            calibration.manifest(self.manifest, diagnostic=False)
        diagnostic_cases, _, _ = calibration.manifest(self.manifest, diagnostic=True)
        self.assertEqual(diagnostic_cases[0].probes, ((1000, 3600),))
        row.pop("probes")
        row["runtime"] = dict(recorded)
        del row["runtime"]["enrollment_id"]
        self.manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "登记编号"):
            calibration.manifest(self.manifest, diagnostic=False)

    def test_runtime_enrollment_aliases_must_identify_distinct_contacts(self):
        self.manifest.write_text(json.dumps(self.fixture()))
        cases, limits, _ = calibration.manifest(self.manifest, diagnostic=False)
        groups, _ = calibration.partition(cases, limits)
        row = {"tenant_id": "tenant", "owner_user_id": "owner", "source": "file", "duration_ms": 9000,
               "recorded_at": 0, "wav_sha256": "a" * 64, "speaker_clustering": "funasr-spectral-short-v1"}
        aliases = groups["enrollment"]
        shared = calibration.EnrollmentEvidence("operation", "contact")
        other = replace(shared, contact_id="another-contact")
        for samples, evidence in (
            (aliases, [shared, shared]),
            ([aliases[0], replace(aliases[1], speaker=aliases[0].speaker)], [shared, other]),
        ):
            with (
                self.subTest(samples=samples),
                patch.object(calibration, "read_snapshot"),
                patch.object(calibration, "read_runtime_recording", return_value=row),
                patch.object(calibration, "read_enrollment_evidence", side_effect=evidence),
                self.assertRaisesRegex(ValueError, "匿名说话人须与 Recorder 联系人一一对应"),
            ):
                calibration.resolve_runtime_cases({"enrollment": samples}, self.root / "runtime.dsn")

    def test_capture_timestamp_conflict_prevents_export_before_inference(self):
        data = self.fixture()
        data["time_zone"] = "Asia/Shanghai"
        self.write_formal_inputs(data)
        instant = int(datetime(2026, 1, 1, 16, 30, tzinfo=timezone.utc).timestamp() * 1000)
        source_hash = hashlib.sha256(data["cases"][0]["id"].encode()).hexdigest()
        row = {"tenant_id": "tenant", "owner_user_id": "owner", "source": "microphone", "recorded_at": instant,
               "source_sha256": source_hash, "duration_ms": 3000}
        with (
            patch.object(sys, "argv", ["calibrate", str(self.manifest), "--reference-corpus", str(self.reference),
                                       "--profile", str(self.profile)]),
            patch.object(calibration, "read_snapshot"),
            patch.object(calibration, "read_runtime_recording", return_value=row),
            patch.object(calibration, "extract_with_outcome") as extract,
            contextlib.redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as rejected,
        ):
            calibration.main()
        self.assertEqual(rejected.exception.code, 2)
        self.assertIn("[recording_date_mismatch]", stderr.getvalue())
        self.assertIn("Asia/Shanghai", stderr.getvalue())
        self.assertIn("2026-01-02", stderr.getvalue())
        self.assertFalse(self.profile.exists())
        extract.assert_not_called()

    def test_calibration_rejects_recordings_with_different_speaker_clustering(self):
        self.manifest.write_text(json.dumps(self.fixture()))
        cases, limits, _ = calibration.manifest(self.manifest, diagnostic=False)
        groups, _ = calibration.partition(cases, limits)
        row = {"tenant_id": "tenant", "owner_user_id": "owner", "source": "file", "duration_ms": 9000,
               "recorded_at": None, "wav_sha256": "a" * 64}
        original = dict(row, speaker_clustering="funasr-spectral-short-v1")
        changed = dict(row, speaker_clustering="nemotron-test")
        samples = {"enrollment": groups["enrollment"][:1], "validation": groups["validation"][:1]}
        with (
            patch.object(calibration, "read_snapshot"),
            patch.object(calibration, "read_runtime_recording", side_effect=[original, changed]),
            patch.object(calibration, "read_enrollment_evidence", return_value=calibration.EnrollmentEvidence("operation", "contact")),
            patch.object(calibration, "read_match_probes", return_value=()),
            self.assertRaisesRegex(ValueError, "说话人分离配置必须一致"),
        ):
            calibration.resolve_runtime_cases(samples, self.root / "runtime.dsn")

    def test_selection_revision_matches_recorder_media_boundary(self):
        baseline = calibration.voice_selection_revision("fixture", "funasr-spectral-short-v1")
        self.assertEqual(baseline, "capture-span-v1+selection-v13-16ecc2857d740be302c548bdcb9a63d0")
        self.assertNotEqual(baseline, calibration.voice_selection_revision("fixture", "nemotron-test"))

    def test_replay_only_scores_reserve_utterances_when_the_first_batch_fails(self):
        candidates = [{"start_ms": i * 3000, "end_ms": i * 3000 + 2500} for i in range(8)]
        intervals = calibration.probe_intervals(candidates)
        with self.assertRaisesRegex(ValueError, "候选区间数"):
            calibration.probe_intervals(candidates + candidates[:1])
        wav = self.root / "multi.wav"
        wav.write_bytes(calibration.pack_wave(b"".join(struct.pack("<h", i) * 48000 for i in range(8))))
        case = calibration.Case("speaker", "session", 1, 300, "validation", recording=wav, probes=intervals)
        version = ("model", "snapshot", "quality")
        rejected = calibration.VoiceAssessment(version, rejection="voice_sample_overlap")
        lower = calibration.VoiceAssessment(version, 1, unit(1))
        higher = calibration.VoiceAssessment(version, 2, unit(2))
        for first, count, winner in ((lower, 4, unit(1)), (rejected, 8, unit(2))):
            with patch.object(calibration, "extract_with_outcome",
                              side_effect=[rejected] * 3 + [first, lower, rejected, higher, rejected]) as extract:
                samples, _, _ = calibration.evaluate_cases({"validation": [case]}, b"diagnostic")
                self.assertEqual(extract.call_count, count)
                self.assertEqual(samples["validation"][0][1], winner)

    def test_reuploaded_wav_cannot_inflate_same_speaker_trials(self):
        self.manifest.write_text(json.dumps(self.fixture()))
        cases, limits, _ = calibration.manifest(self.manifest, diagnostic=False)
        groups, _ = calibration.partition(cases, limits)
        probes = [case for case in groups["validation"] if case.speaker == "a"]
        row = {"tenant_id": "tenant", "owner_user_id": "owner", "source": "file", "duration_ms": 9000,
               "recorded_at": None, "wav_sha256": "a" * 64, "speaker_clustering": "funasr-spectral-short-v1"}
        sources = [dict(row, source_sha256=digit * 64) for digit in "bc"]
        self.assertNotEqual(probes[0].runtime.recording_id, probes[1].runtime.recording_id)
        with (
            patch.object(calibration, "read_snapshot"),
            patch.object(calibration, "read_runtime_recording", side_effect=sources),
            patch.object(calibration, "read_match_probes", side_effect=[((0, 3000),), ((3500, 6500),)]),
            self.assertRaisesRegex(ValueError, "同一说话人的同一份标准 WAV 只能计为一次独立比对"),
        ):
            calibration.resolve_runtime_cases({"validation": probes}, self.root / "runtime.dsn")

        for separate in ([probes[0], replace(probes[1], speaker="b")], probes):
            distinct_wav = separate[1].speaker == "a"
            second = dict(sources[1], wav_sha256="d" * 64) if distinct_wav else sources[1]
            with (
                patch.object(calibration, "read_snapshot"),
                patch.object(calibration, "read_runtime_recording", side_effect=[sources[0], second]),
                patch.object(calibration, "read_match_probes", side_effect=[((0, 3000),), ((3500, 6500),)]),
            ):
                result = calibration.resolve_runtime_cases({"validation": separate}, self.root / "runtime.dsn")
                self.assertEqual(len(result["validation"]), 2)

    def test_rejects_counting_the_same_runtime_recording_under_a_second_session(self):
        data = self.fixture()
        probes = [row for row in data["cases"] if row["split"] == "validation" and row["speaker"] == "a"]
        probes[1]["runtime"]["recording_id"] = probes[0]["runtime"]["recording_id"]
        self.manifest.write_text(json.dumps(data))
        cases, limits, _ = calibration.manifest(self.manifest, diagnostic=False)
        with self.assertRaisesRegex(ValueError, "同一条 Recorder 录音"):
            calibration.partition(cases, limits)

    def test_runtime_binding_rejects_replaced_wav_before_extraction(self):
        source = self.root / "replaced.wav"
        source.write_bytes(calibration.pack_wave(b"\x01\x00" * 80000))
        groups = {
            "enrollment": [calibration.Case("a", "one", 1, 100, "enrollment", recording=source, probes=((0, 3000),),
                                            wav_sha256=b"digest-of-actual-runtime-source")],
        }
        with patch.object(calibration, "extract_with_outcome") as extract, self.assertRaisesRegex(ValueError, "音频指纹"):
            calibration.evaluate_cases(groups, b"manifest")
        extract.assert_not_called()

    def test_runtime_evidence_is_checked_again_after_extraction(self):
        source = self.root / "verified.wav"
        wav = calibration.pack_wave(b"\x01\x00" * 80000)
        source.write_bytes(wav)
        binding = calibration.RuntimeSource("rec_" + "a" * 32, "rec_" + "b" * 32, "rec_" + "c" * 32)
        case = calibration.Case("a", "one", 1, 100, "enrollment", recording=source, runtime=binding)
        verified = replace(case, probes=((0, 3000),), wav_sha256=hashlib.sha256(wav).digest(), runtime_clustering="fixture-config")
        updated = replace(verified, probes=((1000, 4000),))
        with (
            patch.object(calibration, "resolve_runtime_cases", side_effect=[{"enrollment": [verified]}, {"enrollment": [updated]}]),
            patch.object(calibration, "extract_with_outcome", return_value=calibration.VoiceAssessment(("cam", "revision", "quality"), 1.0, unit(0))),
            self.assertRaisesRegex(ValueError, "回执发生变化"),
        ):
            calibration.evaluate_cases({"enrollment": [case]}, b"manifest")

    def test_a_registered_sample_must_match_the_measured_quality_version(self):
        source = self.root / "verified.wav"
        wav = calibration.pack_wave(b"\x10\x00" * 80000)
        source.write_bytes(wav)
        binding = calibration.RuntimeSource("rec_" + "a" * 32, "rec_" + "b" * 32, "rec_" + "c" * 32)
        case = calibration.Case("a", "one", 1, 100, "enrollment", recording=source, runtime=binding)
        evidence = calibration.EnrollmentEvidence("operation", "contact", (0, 3000), "embedding", ("cam", "revision", "old-rule"))
        verified = replace(case, probes=((0, 3000),), wav_sha256=hashlib.sha256(wav).digest(), enrollment_evidence=evidence,
                           runtime_clustering="fixture-config")
        resolved = {"enrollment": [verified]}
        with patch.object(calibration, "resolve_runtime_cases", return_value=resolved):
            with patch.object(calibration, "extract_with_outcome", return_value=calibration.VoiceAssessment(("cam", "revision", "new-rule"), 1.0, unit(0))):
                with self.assertRaisesRegex(ValueError, "版本不一致"):
                    calibration.evaluate_cases({"enrollment": [case]}, b"manifest")
            with patch.object(calibration, "extract_with_outcome", return_value=calibration.VoiceAssessment(
                ("cam", "revision", "new-rule"), rejection="voice_sample_quiet")):
                with self.assertRaisesRegex(ValueError, "当前质量检查"):
                    calibration.evaluate_cases({"enrollment": [case]}, b"manifest")

    def test_formal_calibration_scores_the_authenticated_stored_embedding(self):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        source = self.root / "verified.wav"
        wav = calibration.pack_wave(b"\x10\x00" * 80000)
        source.write_bytes(wav)
        binding = calibration.RuntimeSource("rec_" + "a" * 32, "rec_" + "b" * 32, "rec_" + "c" * 32)
        case = calibration.Case("a", "one", 1, 100, "enrollment", recording=source, runtime=binding)
        key, nonce = bytes(range(32)), bytes(range(12))
        scope = f"recorder-voiceprint-v1\0tenant\0{binding.enrollment_id}".encode()
        stored = unit(0)
        payload = nonce + AESGCM(key).encrypt(nonce, struct.pack("<192f", *stored), scope)
        evidence = calibration.EnrollmentEvidence("operation", "contact", (0, 3000), "embedding",
                                                  ("cam", "revision", calibration.voice_selection_revision("quality", "fixture")),
                                                  "tenant", base64.b64encode(payload).decode())
        reference = {"speaker": "a", "start_ms": 0, "end_ms": 3000}
        resolved = replace(case, probes=((0, 3000),), wav_sha256=hashlib.sha256(wav).digest(),
                           enrollment_evidence=evidence, runtime_clustering="fixture", reference_segments=(reference,))
        references = calibration.ReferenceCorpus({}, "a" * 64)
        result = calibration.VoiceAssessment(("cam", "revision", "quality"), 1.0, unit(1))
        with (
            patch.object(calibration, "resolve_runtime_cases", return_value={"enrollment": [resolved]}),
            patch.object(calibration, "read_voiceprint_key", return_value=key) as read_key,
            patch.object(calibration, "external_voiceprint_key", return_value=None),
            patch.object(calibration, "extract_with_outcome", return_value=result),
        ):
            groups = {"enrollment": [case]}
            samples, _, _ = calibration.evaluate_cases(groups, b"manifest", references)
            self.assertEqual(samples["enrollment"][0][1], stored)
            self.assertNotEqual(samples["enrollment"][0][1], result.embedding)
            read_key.return_value = bytes(reversed(key))
            with self.assertRaisesRegex(ValueError, "已登记声纹无法通过认证"):
                calibration.evaluate_cases(groups, b"manifest", references)

    def test_tuning_finds_shared_review_boundary_across_distances(self):
        trials = [
            calibration.Trial(True, True, .9, .6, 100),
            calibration.Trial(False, False, .1, .04, 100),
            calibration.Trial(False, False, .2, .04, 100),
            calibration.Trial(False, False, .3, .04, 100),
            calibration.Trial(True, True, .92, .5, 300),
            calibration.Trial(False, False, .5, .04, 300),
            calibration.Trial(False, False, .6, .04, 300),
        ]
        limits = {**LIMITS, "min_unknown_rejection_rate": .5}
        thresholds = calibration.tune(trials, limits)
        self.assertGreater(thresholds["review_threshold"], .5)
        self.assertTrue(all(calibration.passes(calibration.score_summary(rows, thresholds), limits)
                            for rows in calibration.by_distance(trials).values()))

    def test_contextual_probe_preserves_original_window_and_sample(self):
        source = self.root / "recording.wav"
        pcm = b"\x10\x00" * 128000 + b"\x20\x00" * 48000 + b"\x30\x00" * 48000
        source.write_bytes(calibration.pack_wave(pcm))
        probe, = calibration.read_contextual_probes(source, [(8000, 11000)])
        self.assertEqual(probe.bounds, (64000, 112000))
        self.assertEqual(probe.sample_digest, hashlib.sha256(b"\x20\x00" * 48000).digest())
        with wave.open(io.BytesIO(probe.wav), "rb") as audio:
            self.assertEqual(audio.getnframes(), 160000)
            self.assertEqual(audio.readframes(160000), pcm[64000 * 2:])
        with self.assertRaisesRegex(ValueError, "超出了原录音"):
            list(calibration.read_contextual_probes(source, [(13000, 16000)]))

    def test_contextual_probe_caps_rounded_recording_end_at_final_sample(self):
        source = self.root / "rounded-end.wav"
        source.write_bytes(calibration.pack_wave(b"\x10\x00" * 80005))
        probe, = calibration.read_contextual_probes(source, [(2000, 5001)])
        self.assertEqual(probe.bounds, (32000, 80005))
        with self.assertRaisesRegex(ValueError, "超出了原录音"):
            list(calibration.read_contextual_probes(source, [(2000, 5002)]))

    def test_contextual_probes_read_only_audio_on_the_same_side_of_the_gap(self):
        source = self.root / "capture.wav"
        left, right = b"\x10\x00" * 80001, b"\x20\x00" * 47999
        source.write_bytes(calibration.pack_wave(left + right))
        before, after = calibration.read_contextual_probes(source, [(1000, 6500), (1000, 5001), (5001, 7501)], (80001,))
        self.assertEqual(before.bounds, (16000, 80001))
        self.assertEqual(after.bounds, (15, 40015))
        self.assertEqual(before.context_digest, hashlib.sha256(left).digest())
        self.assertEqual(after.context_digest, hashlib.sha256(right).digest())

    def test_read_runtime_capture_cuts_binds_sidecar_to_the_same_audio(self):
        key = "b" * 64
        digest = "c" * 64
        owner = hashlib.sha256(b"recorder-owner-v1\0tenant\0owner").hexdigest()
        parent = self.root / owner / key
        parent.mkdir(parents=True)
        sidecar = parent / "capture.json"
        record = {"source": "microphone", "tenant_id": "tenant", "owner_user_id": "owner",
                  "storage_key": key, "wav_bytes": 256044, "wav_sha256": digest}
        body = {"audio": {"storage_key": key, "wav_sha256": digest}, "complete": {"samples": 128000,
                "timeline": {"gaps": [{"kind": "pause", "after_samples": 80001, "duration_ms": 60000}]}}}
        sidecar.write_text(json.dumps(body))
        with patch.dict(calibration.os.environ, {"RECORDER_AUDIO_DIR": str(self.root)}):
            self.assertEqual(calibration.read_runtime_capture_cuts(record), (80001,))
            with self.assertRaisesRegex(ValueError, "与来源音频不一致"):
                calibration.read_runtime_capture_cuts({**record, "wav_sha256": "d" * 64})
            body["complete"]["timeline"]["gaps"][0]["after_samples"] = 128001
            sidecar.write_text(json.dumps(body))
            with self.assertRaisesRegex(ValueError, "采集缺口无效"):
                calibration.read_runtime_capture_cuts(record)

    def test_rejects_probe_taken_before_enrollment_for_profile(self):
        data = self.fixture()
        next(row for row in data["cases"] if row["speaker"] == "a" and row["split"] == "validation")["date"] = "2025-12-31"
        self.manifest.write_text(json.dumps(data))
        cases, limits, _ = calibration.manifest(self.manifest, diagnostic=False)
        with self.assertRaisesRegex(ValueError, "须晚于"):
            calibration.partition(cases, limits)

    def test_all_profile_probes_are_later_than_the_complete_gallery(self):
        data = self.fixture()
        for row in data["cases"]:
            if row["split"] == "enrollment" and row["speaker"] == "b":
                row["date"] = "2026-01-04"
            elif row["split"] == "calibration":
                row["date"] = "2026-01-05"
            elif row["split"] == "validation":
                row["date"] = "2026-01-06"
        self.manifest.write_text(json.dumps(data))
        cases, limits, _ = calibration.manifest(self.manifest, diagnostic=False)
        calibration.partition(cases, limits)

        frozen_day = max(case.capture_day for case in cases if case.split == "enrollment")
        for index, case in enumerate(cases):
            if case.split == "enrollment" or case.speaker == "b":
                continue
            with self.subTest(split=case.split, speaker=case.speaker, distance_cm=case.distance_cm):
                with self.assertRaisesRegex(ValueError, "须晚于整个声纹库的登记录音"):
                    calibration.partition(cases[:index] + [replace(case, capture_day=frozen_day)] + cases[index + 1:], limits)

    def test_rejects_duplicate_pcm_across_groups_even_in_distinct_files(self):
        case_a = calibration.Case("a", "day-one", 1, 100, "enrollment", (Path("one.wav"),))
        case_b = calibration.Case("a", "day-two", 2, 300, "validation", (Path("two.wav"),))
        groups = {"enrollment": [case_a], "calibration": [], "validation": [case_b]}
        with patch.object(calibration, "read_clip", return_value=calibration.ProbeAudio(b"audio", b"digest")):
            with patch.object(calibration, "extract_with_outcome", return_value=calibration.VoiceAssessment(("cam", "revision", "quality"), 1.0, unit(0))):
                with self.assertRaisesRegex(ValueError, "内容相同"):
                    calibration.evaluate_cases(groups, b"manifest")

    def test_rejected_candidates_must_use_the_same_configuration(self):
        case = calibration.Case("a", "day-one", 1, 100, "enrollment", (Path("one.wav"), Path("two.wav")))
        clips = [calibration.ProbeAudio(b"one", b"one"), calibration.ProbeAudio(b"two", b"two")]
        rejected = calibration.VoiceAssessment(("cam", "revision", "old"), rejection="voice_sample_overlap")
        accepted = calibration.VoiceAssessment(("cam", "revision", "new"), 1.0, unit(0))
        with (
            patch.object(calibration, "read_clip", side_effect=clips),
            patch.object(calibration, "extract_with_outcome", side_effect=[rejected, accepted]),
            self.assertRaisesRegex(ValueError, "模型和质量规则版本必须一致"),
        ):
            calibration.evaluate_cases({"enrollment": [case]}, b"manifest")

    def test_original_recording_cannot_leak_between_splits_under_new_filename(self):
        first = self.root / "one.wav"
        second = self.root / "two.wav"
        first.write_bytes(calibration.pack_wave(b"\x10\x00" * 80000))
        second.write_bytes(first.read_bytes())
        groups = {
            "enrollment": [calibration.Case("a", "one", 1, 100, "enrollment", recording=first, probes=((0, 2400),))],
            "validation": [calibration.Case("a", "other", 2, 300, "validation", recording=second, probes=((2600, 5000),))],
        }
        with patch.object(calibration, "extract_with_outcome", return_value=calibration.VoiceAssessment(("cam", "revision", "quality"), 1.0, unit(0))):
            with self.assertRaisesRegex(ValueError, "同一份原录音不能跨组使用"):
                calibration.evaluate_cases(groups, b"manifest")

    def test_rank_contacts_can_improve_a_contact_across_batch_boundaries(self):
        references = [("a", unit(1))] * calibration.MAX_MATCH_REFERENCES
        references.extend([("b", unit(0)), ("a", unit(0)), ("c", unit(2))])
        self.assertEqual(calibration.rank_contacts(unit(0), references), [("a", 1.0), ("b", 1.0), ("c", 0.0)])

    def test_margin_compares_distinct_people(self):
        case = calibration.Case("a", "probe", 12, 100, "calibration", ())
        gallery = [(calibration.Case(speaker, str(day), day, 100, "enrollment", ()), unit(axis))
                   for speaker, day, axis in (("a", 1, 0), ("a", 3, 0), ("b", 2, 1))]
        trial, = calibration.score_trials([(case, unit(0))], gallery)
        self.assertEqual(trial.gap, 1)
        self.assertEqual(trial.days_since_latest_enrollment, 9)
        self.assertTrue(trial.leader_is_correct)

    def test_cutoffs_preserve_margin_from_observed_scores(self):
        calibration_trials = [
            calibration.Trial(True, True, 0.9, 0.6, 100),
            calibration.Trial(False, False, 0.2, 0.05, 300),
        ]
        validation_trials = [
            calibration.Trial(True, True, 0.899, 0.599, 100),
            calibration.Trial(False, False, 0.201, 0.051, 300),
        ]
        cutoffs = calibration.tune(calibration_trials, LIMITS)
        self.assertTrue(calibration.passes(calibration.score_summary(validation_trials, cutoffs), LIMITS))

    def test_quality_rejection_is_not_counted_as_unknown_detection(self):
        trials = [
            calibration.Trial(True, True, 0.9, 0.6, 100),
            calibration.Trial(False, False, None, None, 300),
        ]
        self.assertIsNone(calibration.tune(trials, LIMITS))


if __name__ == "__main__":
    unittest.main()
