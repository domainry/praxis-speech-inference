import hashlib
import itertools
import json
import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

from evaluate_recordings import (CALIBRATION_REPORT_VERSION, REPORT_VERSION, compare_reports, corpus_coverage, diarization, edit_distance, evaluate, load_inputs, long_gap_identity_evidence, match_selection_sha256, normalize_text, prepare_corpus,
                                 read_active_enrollments, read_analysis_windows, read_enrollment_gallery, read_recording, read_voice_match_evidence, reference_voice, require_product_identity_limits, require_verified_match_selections, score_enrollment_samples, score_identity,
                                 score_voice_match_probes, selected_match_interval, speaker_text_errors, summarize, summarize_enrollment_trials, voice_match_completion)
from evaluation_errors import EvaluationError
from evaluate_transcription_diarization import segment_overlap
from recorder_evidence import LOCAL_DSN_FILE, read_snapshot
from speaker_tracks import with_activity_labels


@contextmanager
def temporary_postgres():
    if not LOCAL_DSN_FILE.is_file():
        raise unittest.SkipTest("Recorder PostgreSQL is not configured")
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(LOCAL_DSN_FILE.read_text().strip(), row_factory=dict_row, connect_timeout=5) as database:
        yield database


def segment(start, end, speaker, text=""):
    return {"start_ms": start, "end_ms": end, "speaker": speaker, "text": text}


def reference_distance(left, right):
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        next_row = [i]
        for j, b in enumerate(right, 1):
            next_row.append(min(row[j] + 1, next_row[j - 1] + 1, row[j - 1] + (a != b)))
        row = next_row
    return row[-1]


class RecorderEvaluationTest(unittest.TestCase):
    @contextmanager
    def assertIssue(self, code, **details):
        with self.assertRaises(EvaluationError) as failure:
            yield failure
        self.assertEqual(failure.exception.code, code)
        for key, expected in details.items():
            self.assertEqual(failure.exception.context[key], expected, key)

    def test_match_receipt_resolves_two_windows_from_one_transcript_segment(self):
        early = {"segment_id": "segment-a", "start_ms": 100, "end_ms": 12100}
        late = {"segment_id": "segment-a", "start_ms": 12100, "end_ms": 24100}
        row = {"source_enrollment": "enrollment-a", "contact": "contact-a", "probe_segment": "segment-a",
               "finished_at": 31000, "scored": True, "failure_code": None, "selection_versions": 1,
               "probe_candidates": json.dumps([late])}
        row["selection_sha256"] = match_selection_sha256(row, 30000)
        self.assertIsNotNone(row["selection_sha256"])

        row["probe_candidates"] = json.dumps([early, late])
        self.assertEqual(selected_match_interval(row, 30000), (12100, 24100))
        self.assertEqual(require_verified_match_selections([row], 30000), 1)

        row["selection_sha256"] = "f" * 64
        self.assertIsNone(selected_match_interval(row, 30000))
        with self.assertIssue("match_selection_mismatch"):
            require_verified_match_selections([row], 30000)

    def test_formal_upload_timing_uses_only_the_server_receipt(self):
        db = Mock()
        db.execute.return_value.fetchall.return_value = []
        info = {"source_sha256": "a" * 64, "wav_sha256": "b" * 64, "duration_ms": 1000,
                "finished_at": 5500, "saved_at": 5250, "status": "failed", "failure_code": "fixture", "attempts": 1,
                "tenant_id": "tenant", "owner_user_id": "owner"}
        sample = {"id": "short", "source_sha256": info["source_sha256"], "duration_ms": 1000}
        binding = {"id": "recording", "upload_started_at_ms": 100}
        with (
            patch("evaluate_recordings.read_recording_info", return_value=info),
            patch("evaluate_recordings.audio_evidence", return_value={"source": "file", "first_chunk_received_at": 5100}) as verify_audio,
        ):
            _, ordinary, _, _ = read_recording(db, binding, sample)
            self.assertEqual(ordinary["time"]["upload_to_result_ms"], 5400)
            for supplied in (binding, {"id": binding["id"]}):
                _, report, _, _ = read_recording(db, supplied, sample, audio_root=Path("unused"), require_upload_receipt=True)
                self.assertEqual(report["time"]["upload_to_result_ms"], 400)
                self.assertEqual(report["upload_time_source"], "recorder_first_chunk")
            verify_audio.return_value = {"source": "file"}
            with self.assertIssue("missing_first_chunk"):
                read_recording(db, binding, sample, audio_root=Path("unused"), require_upload_receipt=True)

    def test_runtime_evidence_uses_read_only_repeatable_snapshot(self):
        with temporary_postgres() as writer, self.assertIssue("snapshot_read_failed", state="25006"):
            with read_snapshot(LOCAL_DSN_FILE) as database:
                self.assertEqual(database.execute("SHOW transaction_read_only").fetchone(), {"transaction_read_only": "on"})
                self.assertEqual(database.execute("SHOW transaction_isolation").fetchone(), {"transaction_isolation": "repeatable read"})
                initial = database.execute("SELECT pg_current_snapshot()::text AS snapshot").fetchone()
                writer.execute("SELECT pg_current_xact_id()")
                writer.commit()
                self.assertEqual(database.execute("SELECT pg_current_snapshot()::text AS snapshot").fetchone(), initial)
                self.assertEqual(database.execute("SELECT current_schema() AS name").fetchone()["name"], "recorder_enterprise")
                database.execute("DELETE FROM recording WHERE FALSE")

    def test_missing_evidence_schema_cannot_fall_back_to_public(self):
        if not LOCAL_DSN_FILE.is_file():
            self.skipTest("local PostgreSQL DSN is unavailable")
        with self.assertIssue("unavailable_schema"):
            with read_snapshot(LOCAL_DSN_FILE, schema="not_a_recorder_schema, public"):
                self.fail("a missing schema must not expose another installation")

    def test_analysis_window_receipt_reads_only_the_current_attempt_and_owner(self):
        with temporary_postgres() as db:
            db.execute("""
                CREATE TEMP TABLE recording (tenant_id text, owner_user_id text, recording_id text, attempts int,
                    status text, analysis_updated_at bigint, deleted boolean);
                CREATE TEMP TABLE analysis_job (tenant_id text, recording text, analysis_job_id text, attempts int, status text, deleted boolean);
                CREATE TEMP TABLE record_timer (tenant_id text, record_id text, record_timer_id text, object_key text,
                    target_key text, payload_json text, deleted boolean);
                CREATE TEMP TABLE _operations (tenant_id text, reference text, resource_id text, action_key text, owner text,
                    kind text, status text, finished_at bigint, result_json text);
                INSERT INTO recording VALUES ('tenant','owner','r',2,'succeeded',500,FALSE);
                INSERT INTO analysis_job VALUES ('tenant','r','job',2,'succeeded',FALSE);
                INSERT INTO record_timer VALUES
                    ('tenant','r','old','recording','recording.analyze','{"job_id":"job","attempt":1}',FALSE),
                    ('tenant','r','current','recording','recording.analyze','{"job_id":"job","attempt":2}',FALSE);
                INSERT INTO _operations VALUES
                    ('tenant','old','r','recording.analyze','action','action.execution','succeeded',600,
                     '{"output":{"status":"succeeded","window_bounds_ms":[0,1000,0,1000]}}'),
                    ('other','current','r','recording.analyze','action','action.execution','succeeded',600,
                     '{"output":{"status":"succeeded","window_bounds_ms":[0,1000,0,1000]}}'),
                    ('tenant','current','r','recording.analyze','action','action.execution','succeeded',499,
                     '{"output":{"status":"succeeded","window_bounds_ms":[0,1000,0,1000]}}');
            """)
            scope = ("r", "tenant", "owner")
            self.assertEqual(read_analysis_windows(db, scope, 1000), [])
            db.execute("""INSERT INTO _operations VALUES
                ('tenant','current','r','recording.analyze','action','action.execution','succeeded',600,
                 '{"output":{"status":"succeeded","window_bounds_ms":[0,400,0,450,400,1000,350,1000]}}')""")
            self.assertEqual(read_analysis_windows(db, scope, 1000), [(0, 400, 0, 450), (400, 1000, 350, 1000)])
            db.execute("""INSERT INTO _operations VALUES
                ('tenant','current','r','recording.analyze','action','action.execution','succeeded',601,
                 '{"output":{"status":"succeeded","window_bounds_ms":[0, 400, 0, 450, 400, 1000, 350, 1000]}}')""")
            self.assertEqual(read_analysis_windows(db, scope, 1000), [(0, 400, 0, 450), (400, 1000, 350, 1000)])
            db.execute("DELETE FROM _operations WHERE finished_at = 601")
            self.assertEqual(read_analysis_windows(db, ("r", "tenant", "other-owner"), 1000), [])
            db.execute("""INSERT INTO _operations VALUES
                ('tenant','current','r','recording.analyze','action','action.execution','succeeded',601,
                 '{"output":{"status":"succeeded","window_bounds_ms":[0,1000,0,1000]}}')""")
            with self.assertIssue("conflicting_windows"):
                read_analysis_windows(db, scope, 1000)
            db.execute("DELETE FROM _operations WHERE finished_at = 601")
            db.execute("""UPDATE _operations SET result_json = '{"output":{"status":"succeeded","window_bounds_ms":[0,400,0,450,410,1000,350,1000]}}'
                          WHERE reference='current' AND tenant_id='tenant' AND finished_at=600""")
            with self.assertIssue("invalid_windows"):
                read_analysis_windows(db, scope, 1000)

    def test_edit_distance_handles_chinese_and_long_recordings(self):
        words = ["".join(chars) for size in range(5) for chars in itertools.product("甲乙", repeat=size)]
        for left in words:
            for right in words:
                self.assertEqual(edit_distance(left, right), reference_distance(left, right))
        self.assertEqual(edit_distance("语音转录" * 10000, "语音转录" * 10000 + "结束"), 2)
        self.assertEqual(normalize_text([segment(0, 4, "a", "你好， Ａ！"), segment(5, 9, "b", " 回答。")]), "你好a回答")

    def test_diarization_counts_overlap_and_optimal_label_permutation(self):
        truth = [segment(100, 500, "a"), segment(300, 600, "b")]
        model = [segment(50, 250, "9"), segment(150, 260, "9"), segment(260, 500, "9"),
                 segment(400, 550, "7"), segment(550, 600, None)]
        counts, mapping, ranges = diarization(truth, model)
        self.assertEqual(mapping, {"a": "9", "b": "7"})
        self.assertEqual(counts, {
            "reference_speaker_ms": 700, "missed_ms": 100, "false_alarm_ms": 50, "confusion_ms": 50,
            "overlap_reference_ms": 200, "overlap_predicted_ms": 100, "overlap_detected_ms": 100,
        })
        self.assertEqual(ranges, [(300, 400), (400, 500)])
        row = {"diarization": counts, "asr": {"reference_chars": 0, "edit_count": 2,
                                             "speaker_attributed_reference_chars": 0, "speaker_attributed_edit_count": 2},
               "enrollment": Counter(), "time": {"inference_ms": 30, "save_to_result_ms": 60, "upload_to_result_ms": None}, "status": "succeeded"}
        result = summarize([row], False)
        self.assertIsNone(result["asr"]["cer"])
        self.assertEqual(result["diarization"]["der"], 200 / 700)
        self.assertEqual(result["diarization"]["overlap_recall"], 0.5)
        self.assertEqual(result["diarization"]["overlap_precision"], 1)
        self.assertEqual(result["time"]["inference_ms"], {"count": 1, "p50": 30, "p95": 30, "max": 30})
        self.assertNotIn("upload_to_result_ms", result["time"])

    def test_voice_timing_waits_for_all_scoped_match_receipts(self):
        with temporary_postgres() as db:
            db.execute("""
                CREATE TEMP TABLE analysis_job (analysis_job_id text, tenant_id text, recording text, status text,
                                                attempts bigint, deleted boolean, id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY);
                CREATE TEMP TABLE speaker_voice_match (speaker_voice_match_id text, tenant_id text, recording text, status text,
                    failure_code text, deleted boolean, id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    speaker_label text, contact text, enrollment text, match_profile text, speaker_model_id text,
                    speaker_model_revision text, review_threshold double precision, candidate_threshold double precision,
                    match_margin double precision, score double precision, source_segment text, updated_at bigint DEFAULT 1100);
                CREATE TEMP TABLE record_timer (record_timer_id text, tenant_id text, record_id text, object_key text,
                    target_key text, timer_key text, status text, payload_json text, deleted boolean,
                    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY);
                CREATE TEMP TABLE _operations (tenant_id text, reference text, resource_id text, action_key text, owner text,
                    kind text, status text, finished_at bigint, result_json text, operation_id text DEFAULT md5(random()::text));
                INSERT INTO analysis_job (analysis_job_id, tenant_id, recording, status, attempts, deleted)
                    VALUES ('job', 'tenant', 'rec', 'succeeded', 2, FALSE);
                INSERT INTO speaker_voice_match (speaker_voice_match_id, tenant_id, recording, status, failure_code, deleted) VALUES
                    ('m1','tenant','rec','reference',NULL,FALSE),
                    ('m2','tenant','rec','queued',NULL,FALSE),
                    ('short','tenant','rec','unknown','recorder.voice_sample_unavailable',FALSE),
                    ('ignored','other','rec','queued',NULL,FALSE);
                INSERT INTO record_timer (record_timer_id, tenant_id, record_id, object_key, target_key, timer_key, status, payload_json, deleted) VALUES
                    ('t1','tenant','rec','recording','recording.process_voice_match','m1','fired',
                     '{"match_id":"m1","analysis_job_id":"job","probes":[{"segment_id":"seg1","start_ms":0,"end_ms":3200}]}',FALSE),
                    ('t2','tenant','rec','recording','recording.process_voice_match','m2','leased',
                     '{"match_id":"m2","analysis_job_id":"job","match_updated_at":"1970-01-01T00:00:01.1Z"}',FALSE);
                INSERT INTO _operations VALUES
                    ('tenant','t1','rec','recording.process_voice_match','action','action.execution','succeeded',1500,
                     '{"output":{"status":"reference"}}'),
                    ('other','t2','rec','recording.process_voice_match','action','action.execution','succeeded',9000,
                     '{"output":{"status":"reference"}}');
            """)
            db.execute("""UPDATE speaker_voice_match
                SET source_segment='seg1', score=0.8, speaker_label='0', enrollment='enrollment1', contact='contact1'
                WHERE speaker_voice_match_id='m1'""")
            scope = ("rec", "tenant", "owner")
            def voice_evidence(attempt=2):
                return read_voice_match_evidence(db, scope, attempt, 1000)

            counts, finished = voice_match_completion(voice_evidence())
            self.assertEqual(counts, {"scheduled": 2, "completed": 1, "no_probe": 1, "pending": 1, "missing_receipt": 0})
            self.assertIsNone(finished)

            db.execute("UPDATE speaker_voice_match SET status='unknown' WHERE speaker_voice_match_id='m2'")
            db.execute("""INSERT INTO _operations VALUES
                ('tenant','t2','rec','recording.process_voice_match','action','action.execution','succeeded',1800,
                 '{"output":{"status":"unknown"}}')""")
            db.execute("""UPDATE _operations SET result_json=jsonb_set(result_json::jsonb, '{output,gallery_sha256}', to_jsonb(%s::text))::text
                       WHERE reference='t1' OR tenant_id='other'""", ("a" * 64,))
            db.execute("UPDATE _operations SET result_json=jsonb_set(result_json::jsonb, '{output,selection_sha256}', to_jsonb(%s::text))::text WHERE reference='t1'",
                       ("63bd0bc75d8e4a199257936a459c3cb851070ac1c06d8fa70f440957be873af5",))
            matches = voice_evidence()
            counts, finished = voice_match_completion(matches)
            self.assertEqual(counts, {"scheduled": 2, "completed": 2, "no_probe": 1, "pending": 0, "missing_receipt": 0})
            self.assertEqual(finished, 1800)
            self.assertEqual([row["gallery_sha256"] for row in matches if row["gallery_versions"]], ["a" * 64])
            self.assertEqual([row["source_enrollment"] for row in matches if row["scored"]], ["enrollment1"])
            self.assertEqual(require_verified_match_selections(matches, 4000), 1)
            db.execute("UPDATE speaker_voice_match SET enrollment='other' WHERE speaker_voice_match_id='m1'")
            with self.assertIssue("match_selection_mismatch"):
                require_verified_match_selections(voice_evidence(), 4000)
            db.execute("UPDATE speaker_voice_match SET enrollment='enrollment1' WHERE speaker_voice_match_id='m1'")
            db.execute("UPDATE record_timer SET payload_json=jsonb_set(payload_json::jsonb, '{probes,0,end_ms}', '3100')::text WHERE record_timer_id='t1'")
            with self.assertIssue("match_selection_mismatch"):
                require_verified_match_selections(voice_evidence(), 4000)
            db.execute("UPDATE record_timer SET payload_json=jsonb_set(payload_json::jsonb, '{probes,0,end_ms}', '3200')::text WHERE record_timer_id='t1'")
            outcome = score_voice_match_probes(matches, {"a": "0"}, [segment(0, 3200, "a")], 4000)
            self.assertEqual(outcome, [{"speaker_label": "0", "start_ms": 0, "end_ms": 3200, "outcome": "same",
                                       "overlap_ms": 0, "reference_speaker": "a"}])
            self.assertTrue(all(row["gallery_sha256"] is None for row in voice_evidence(attempt=1)))

            db.execute("UPDATE record_timer SET status='fired' WHERE record_timer_id='t2'")
            db.execute("UPDATE _operations SET finished_at=900 WHERE tenant_id='tenant' AND reference='t2'")
            counts, finished = voice_match_completion(voice_evidence())
            self.assertEqual(counts["missing_receipt"], 1)
            self.assertIsNone(finished)

            counts, finished = voice_match_completion(voice_evidence(attempt=1))
            self.assertEqual(counts["no_probe"], 1)
            self.assertEqual(counts["missing_receipt"], 2)
            self.assertIsNone(finished)

            db.execute("UPDATE speaker_voice_match SET status='queued', updated_at=2100 WHERE speaker_voice_match_id='m1'")
            probes = [{"segment_id": "seg1", "start_ms": 1000, "end_ms": 3900}]
            db.execute("""INSERT INTO record_timer
                (record_timer_id, tenant_id, record_id, object_key, target_key, timer_key, status, payload_json, deleted)
                VALUES ('t3','tenant','rec','recording','recording.process_voice_match','m1-rescheduled','scheduled',%s,FALSE)""",
                (json.dumps({"match_id": "m1", "analysis_job_id": "job", "match_updated_at": "1970-01-01T00:00:02.1Z", "probes": probes}),))
            match = next(row for row in voice_evidence() if row["speaker_label"] == "0")
            self.assertEqual(match["timer_id"], "t3")
            self.assertEqual(voice_match_completion([match]),
                             ({"scheduled": 1, "completed": 0, "no_probe": 0, "pending": 1, "missing_receipt": 0}, None))
            db.execute("""INSERT INTO record_timer
                (record_timer_id, tenant_id, record_id, object_key, target_key, timer_key, status, payload_json, deleted)
                SELECT 'duplicate', tenant_id, record_id, object_key, target_key, 'm1-duplicate', status, payload_json, deleted
                FROM record_timer WHERE record_timer_id='t3'""")
            with self.assertIssue("duplicate_match_job"):
                voice_evidence()
            db.execute("DELETE FROM record_timer WHERE record_timer_id='duplicate'")

            db.execute("UPDATE speaker_voice_match SET status='reference', updated_at=2300 WHERE speaker_voice_match_id='m1'")
            db.execute("UPDATE record_timer SET status='fired' WHERE record_timer_id='t3'")
            digest = match_selection_sha256(dict(match, probe_candidates=json.dumps(probes), finished_at=2350), 4000)
            self.assertIsNotNone(digest)
            db.execute("""INSERT INTO _operations (tenant_id, reference, resource_id, action_key, owner, kind, status, finished_at, result_json)
                VALUES ('tenant','t3','rec','recording.process_voice_match','action','action.execution','succeeded',2350,%s),
                       ('tenant','t1','rec','recording.process_voice_match','action','action.execution','succeeded',2800,
                        '{"output":{"status":"superseded"}}')""",
                (json.dumps({"output": {"status": "reference", "gallery_sha256": "b" * 64, "selection_sha256": digest}}),))
            match = next(row for row in voice_evidence() if row["speaker_label"] == "0")
            self.assertEqual((match["timer_id"], match["finished_at"], match["gallery_sha256"]), ("t3", 2350, "b" * 64))
            self.assertEqual(require_verified_match_selections([match], 4000), 1)
            self.assertEqual(selected_match_interval(match, 4000), (1000, 3900))

            db.execute("""UPDATE speaker_voice_match SET status='unknown', updated_at=2900,
                failure_code='recorder.voice_sample_unavailable', score=NULL WHERE speaker_voice_match_id='m1'""")
            match = next(row for row in voice_evidence() if row["speaker_label"] == "0")
            self.assertEqual(voice_match_completion([match]),
                             ({"scheduled": 0, "completed": 0, "no_probe": 1, "pending": 0, "missing_receipt": 0}, None))

            db.execute("DELETE FROM speaker_voice_match WHERE speaker_voice_match_id IN ('m1','m2')")
            counts, finished = voice_match_completion(voice_evidence())
            self.assertEqual(counts, {"scheduled": 0, "completed": 0, "no_probe": 1, "pending": 0, "missing_receipt": 0})
            self.assertIsNone(finished)

    def test_speaker_attributed_text_scores_permuted_streams_and_unmatched_speakers(self):
        reference = [segment(0, 4, "a", "甲乙"), segment(1, 6, "b", "丙丁"), segment(6, 9, "a", "戊")]
        reordered = [segment(0, 4, "speaker-1", "丙丁"), segment(1, 6, "speaker-2", "甲乙戊")]
        self.assertEqual(speaker_text_errors(reference, reordered), (5, 0))
        self.assertEqual(speaker_text_errors(reference, reordered + [segment(9, 10, "other", "己")]), (5, 1))
        self.assertEqual(speaker_text_errors(reference, reordered[:1]), (5, 3))
        self.assertEqual(speaker_text_errors(reference, [segment(0, 9, "speaker-2", "甲乙戊丙丁")]), (5, 4))
        self.assertEqual(speaker_text_errors([], []), (0, 0))

    def test_baseline_shows_identity_changes_even_when_the_overall_rates_match(self):
        def probe(speaker, start, end, outcome, label):
            return {"reference_speaker": speaker, "start_ms": start, "end_ms": end,
                    "outcome": "same", "identity_outcome": outcome, "speaker_label": label}

        row = {
            "diarization": diarization([segment(0, 8000, "a")], [segment(0, 8000, "x")])[0],
            "asr": {"reference_chars": 1, "edit_count": 0, "speaker_attributed_reference_chars": 1,
                    "speaker_attributed_edit_count": 0},
            "enrollment": {}, "time": {"audio_ms": 8000}, "status": "succeeded",
            "identity": {"known": 2, "known_profiled": 2, "known_correct": 1, "known_rejected": 1,
                         "unknown": 1, "unknown_profiled": 1, "unknown_review": 1},
            "identity_unresolved_reasons": {"known": {}, "unknown": {}},
            "recording_binding_sha256": "a" * 64, "normalized_wav_sha256": "b" * 64,
            "voice_gallery_sha256": "c" * 64,
            "voice_match_probes": [probe("a", 0, 2500, "correct", "0"), probe("b", 2500, 5000, "rejected", "1"),
                                   probe("other", 5000, 7500, "review", "2")],
        }
        baseline = {
            "version": REPORT_VERSION, "scope": "evaluation", "corpus_sha256": "fixed",
            "voice_profile": "profile", "voice_enrolled_speakers_sha256": "mapped-speakers",
            "voice_profile_parameters": {"speaker_model_id": "CAM++", "speaker_model_revision": "r1",
                                         "review_threshold": .2, "candidate_threshold": .7, "match_margin": .1},
            "total": summarize([row], True), "cases": {"meeting": row},
            "by_scenario": {}, "by_distance_cm": {}, "by_device": {}, "by_device_distance": {},
        }
        current = deepcopy(baseline)
        current["cases"]["meeting"].update(recording_binding_sha256="d" * 64, voice_match_probes=[
            probe("a", 0, 2500, "rejected", "3"), probe("b", 2500, 5000, "correct", "4"),
            probe("other", 5300, 7800, "review", "5"),
        ])
        current["total"] = summarize(list(current["cases"].values()), True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "before.json"
            path.write_text(json.dumps(baseline))
            result = compare_reports(path, current)
            self.assertEqual(result["total"]["known_candidate_accuracy"]["delta"], 0)
            self.assertEqual(result["total"]["known_rejection_rate"]["delta"], 0)
            self.assertEqual(result["identity_probe_changes"], {
                "shared_intervals": 2, "changed_shared_intervals": 2,
                "baseline_only_intervals": 1, "current_only_intervals": 1,
                "cases": {"meeting": [
                    {"reference_speaker": "a", "start_ms": 0, "end_ms": 2500,
                     "before": {"correct": 1}, "after": {"rejected": 1}},
                    {"reference_speaker": "b", "start_ms": 2500, "end_ms": 5000,
                     "before": {"rejected": 1}, "after": {"correct": 1}},
                    {"reference_speaker": "other", "start_ms": 5000, "end_ms": 7500,
                     "before": {"review": 1}, "after": {}},
                    {"reference_speaker": "other", "start_ms": 5300, "end_ms": 7800,
                     "before": {}, "after": {"review": 1}},
                ]},
            })
            for bad_probes in (
                row["voice_match_probes"][:-1],
                [*row["voice_match_probes"][:-1], probe("other", 5000, 8001, "review", "2")],
            ):
                invalid = deepcopy(baseline)
                invalid["cases"]["meeting"]["voice_match_probes"] = bad_probes
                path.write_text(json.dumps(invalid))
                with self.assertIssue("invalid_identity_details", case="meeting"):
                    compare_reports(path, current)

    def test_product_sample_minimum_counts_people_per_recording_without_losing_decisions(self):
        limits = {"min_cases_per_group": 2, "min_correct_candidate_rate": 1, "max_false_candidate_rate": 0,
                  "max_known_rejection_rate": 0, "min_unknown_rejection_rate": 1}
        meeting = {
            "identity_condition": {"device": "MacBook", "distance_cm": 300},
            "identity_people": {"a": "known", "visitor": "unknown"},
            "identity_unresolved_reasons": {"known": {}, "unknown": {}},
            "identity": {"known": 2, "known_profiled": 2, "known_correct": 2,
                         "unknown": 2, "unknown_profiled": 2, "unknown_rejected": 2},
            "voice_match_probes": [{"speaker_label": f"local-{index}", "reference_speaker": speaker, "identity_outcome": outcome}
                                   for index, (speaker, outcome) in enumerate([
                                       ("a", "correct"), ("a", "correct"), ("visitor", "rejected"), ("visitor", "rejected"),
                                   ])],
        }
        with self.assertIssue("insufficient_trials", device="MacBook", distance="300 cm", actual=1, group="known"):
            require_product_identity_limits({"long": meeting}, limits)
        second = deepcopy(meeting)
        second["identity_condition"]["distance_cm"] = 100
        with self.assertIssue("insufficient_trials", distance="300 cm"):
            require_product_identity_limits({"long": meeting, "separate": second}, limits)
        second["identity_condition"]["distance_cm"] = 300
        require_product_identity_limits({"long": meeting, "separate": second}, limits)
        second["identity_people"]["invented"] = "known"
        with self.assertIssue("inconsistent_identity_counts"):
            require_product_identity_limits({"long": meeting, "separate": second}, limits)

    def test_activity_reassignment_preserves_text_and_leaves_tied_unknown_speaker_unassigned(self):
        model = [segment(0, 1000, "x", "甲"), segment(1000, 2000, "x", "乙"), segment(2000, 3000, None, "丙")]
        tracks = [segment(0, 900, "a"), segment(1000, 2000, "b"), segment(2000, 2500, "a"), segment(2500, 3000, "b")]
        self.assertEqual(with_activity_labels(model, tracks), [segment(0, 1000, "track-a", "甲"),
                         segment(1000, 2000, "track-b", "乙"), segment(2000, 3000, None, "丙")])

    def test_single_track_reassignment_keeps_the_global_label_when_a_sentence_contains_two_turns(self):
        model = [segment(0, 2000, "x", "甲"), segment(2000, 3000, "x", "乙"), segment(4000, 4900, "x", "丙")]
        tracks = [segment(0, 2000, "a"), segment(2000, 2700, "b"), segment(2750, 3000, "a"),
                  segment(4000, 4900, "b")]
        self.assertEqual(with_activity_labels(model, tracks)[1]["speaker"], "track-b")
        self.assertEqual(with_activity_labels(model, tracks, require_single_track=True), [
            segment(0, 2000, "track-a", "甲"), segment(2000, 3000, "track-a", "乙"),
            segment(4000, 4900, "track-b", "丙"),
        ])

    def test_whole_recording_recovers_an_unmapped_fragment_from_two_independent_sentences(self):
        model = [segment(0, 9000, "primary"), segment(10000, 11000, "fragment"),
                 segment(12000, 13000, "fragment"), segment(14000, 15000, "fragment"),
                 segment(16000, 24000, "other")]
        tracks = [segment(0, 9000, "a"), segment(10000, 11000, "a"), segment(12000, 13000, "a"),
                  segment(16000, 24000, "b")]
        self.assertEqual(with_activity_labels(model, tracks, require_single_track=True)[3]["speaker"], "asr-fragment")

        def recovered(source, activity):
            return with_activity_labels(source, activity, require_single_track=True, recover_fragments=True)

        self.assertEqual(recovered(model, tracks)[3]["speaker"], "track-a")
        duplicate = [model[0], model[1], model[1], *model[3:]]
        self.assertEqual(recovered(duplicate, tracks)[3]["speaker"], "asr-fragment")
        conflicting_anchor = [*tracks[:2], segment(12000, 13000, "b"), tracks[3]]
        self.assertEqual(recovered(model, conflicting_anchor)[3]["speaker"], "asr-fragment")
        rival_activity = [*tracks, segment(14200, 14400, "b")]
        self.assertEqual(recovered(model, rival_activity)[3]["speaker"], "asr-fragment")
        overlap = [*rival_activity, segment(14200, 14400, "a")]
        self.assertEqual(recovered(model, overlap)[3]["speaker"], "asr-fragment")

    def test_tie_at_a_turn_change_needs_independent_solo_evidence_on_the_same_side(self):
        fixed = [segment(0, 8000, "first"), segment(10000, 18000, "second")]
        anchors = [segment(23500, 24000, "fragment"), segment(24500, 25000, "fragment")]
        tied = segment(22100, 22400, "fragment", "交接")
        base = [segment(0, 8000, "a"), segment(10000, 18000, "b")]
        both = [segment(20000, 22500, "a"), segment(22000, 26000, "b")]

        def assigned(tracks, evidence=anchors, target=tied):
            rows = [*fixed, target, *evidence]
            output = with_activity_labels(rows, [*base, *tracks], require_single_track=True, recover_fragments=True)
            self.assertEqual(output[2]["text"], target["text"])
            return output[2]["speaker"]

        self.assertEqual(assigned(both), "track-b")
        self.assertEqual(assigned([*both, segment(22200, 22250, "b")]), "track-b")
        self.assertEqual(assigned(both, [segment(20100, 20500, "fragment"),
                                         segment(21000, 21500, "fragment")]), "track-a")
        self.assertEqual(assigned(both, [anchors[0], anchors[0]]), "asr-fragment")
        self.assertEqual(assigned(both, [*anchors, segment(20500, 21000, "fragment")]), "asr-fragment")
        # A direct vote for the other participant still matters if that
        # sentence ends in overlap and therefore cannot be a clean anchor.
        self.assertEqual(assigned(both, [*anchors, segment(21000, 22100, "fragment")]), "asr-fragment")
        self.assertEqual(assigned([both[0], segment(22000, 23000, "b"),
                                   segment(23100, 26000, "b")]), "asr-fragment")
        self.assertEqual(assigned([*both, segment(22200, 22250, "c")]), "asr-fragment")
        # A brief third-party interjection may be enclosed in the main turn.
        self.assertEqual(assigned([segment(22000, 22500, "a"), segment(20000, 26000, "b")]), "asr-fragment")
        self.assertIsNone(assigned(both, target=segment(22100, 22400, None)))

    def test_whole_recording_fills_only_unmapped_sentences_with_a_unique_majority_track(self):
        model = [
            segment(0, 9000, "primary", "甲"), segment(10000, 19000, "other", "乙"),
            segment(20000, 21000, "majority", "丙"), segment(22000, 23000, "tie", "丁"),
            segment(23000, 25080, "short", "戊"), segment(26000, 27000, "duplicate", "己"),
            segment(28000, 29000, "half", "庚"), segment(30000, 31000, "primary", "辛"),
        ]
        tracks = [
            segment(0, 9000, "a"), segment(10000, 19000, "b"),
            segment(20000, 20800, "a"), segment(20200, 20700, "b"),
            segment(22000, 22800, "a"), segment(22200, 23000, "b"),
            segment(23000, 23039, "a"),
            segment(26000, 26400, "a"), segment(26000, 26400, "a"),
            segment(28000, 28500, "a"),
            segment(30000, 30600, "a"), segment(30200, 30900, "b"),
        ]
        direct = with_activity_labels(model, tracks, require_single_track=True)
        self.assertEqual(direct[2]["speaker"], "asr-majority")
        recovered = with_activity_labels(model, tracks, require_single_track=True, recover_fragments=True)
        self.assertEqual(recovered, [*direct[:2], dict(direct[2], speaker="track-a"), *direct[3:]])
        self.assertEqual([row["speaker"] for row in recovered], [
            "track-a", "track-b", "track-a", "asr-tie", "asr-short", "asr-duplicate", "asr-half", "track-a",
        ])

    def test_overlap_flags_are_scored_inside_each_original_utterance(self):
        model = [segment(0, 1000, "x"), segment(1000, 2000, "x")]
        reference = [segment(0, 2000, "a"), segment(500, 1000, "b"), segment(1700, 2050, "b")]
        tracks = [segment(0, 2000, "1"), segment(600, 1000, "2"), segment(1950, 2200, "2")]
        self.assertEqual(segment_overlap(reference, model, tracks), {
            "total_segments": 2, "reference_overlap_segments": 2, "flagged_segments": 1, "flagged_correctly": 1,
        })

    def test_overlap_metrics_ignore_duplicate_intervals_from_the_same_speaker(self):
        truth = [segment(0, 400, "a"), segment(200, 300, "b")]
        model = [segment(0, 400, "1"), segment(100, 300, "1"), segment(250, 350, "2")]
        counts, _, _ = diarization(truth, model)
        self.assertEqual(counts["overlap_reference_ms"], 100)
        self.assertEqual(counts["overlap_predicted_ms"], 100)
        self.assertEqual(counts["overlap_detected_ms"], 50)

    def test_comparison_requires_the_same_corpus_and_tracks_undefined_metrics(self):
        counts, _, _ = diarization([segment(0, 500, "a")], [segment(0, 500, "9")])
        row = {"diarization": counts, "asr": {"reference_chars": 8, "edit_count": 2,
                                             "speaker_attributed_reference_chars": 8, "speaker_attributed_edit_count": 4},
               "enrollment": Counter(), "time": {"inference_ms": 25, "save_to_result_ms": 40, "upload_to_result_ms": None},
               "status": "succeeded", "recording_binding_sha256": "a" * 64, "normalized_wav_sha256": "f" * 64}
        previous = summarize([row], False)
        row["asr"]["edit_count"] = 1
        row["asr"]["speaker_attributed_edit_count"] = 3
        row["time"]["inference_ms"] = 15
        current = summarize([row], False)
        report = {"version": REPORT_VERSION, "scope": "evaluation", "corpus_sha256": "test-corpus", "voice_profile": None, "voice_enrolled_speakers_sha256": None,
                  "total": current, "by_scenario": {"single": current}, "by_distance_cm": {"100": current},
                  "by_device": {"microphone": current}, "by_device_distance": {"microphone": {"100": current}},
                  "cases": {"sample": row}}
        baseline = deepcopy(report)
        baseline.update(total=previous, by_scenario={"single": previous}, by_distance_cm={"100": previous},
                        by_device={"microphone": previous}, by_device_distance={"microphone": {"100": previous}})
        baseline["cases"]["sample"]["recording_binding_sha256"] = "b" * 64
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.json"
            path.write_text(json.dumps(baseline))
            comparison = compare_reports(path, report)
            self.assertEqual(comparison["total"]["cer"], {"before": 0.25, "after": 0.125, "delta": -0.125})
            self.assertEqual(comparison["by_scenario"]["single"]["inference_ms_p95"]["delta"], -10)
            self.assertEqual(comparison["by_distance_cm"]["100"]["overlap_recall"], {"before": None, "after": None, "delta": None})
            self.assertEqual(comparison["by_device"]["microphone"]["cpcer"], {"before": 0.5, "after": 0.375, "delta": -0.125})
            self.assertEqual(comparison["by_device_distance"]["microphone"]["100"]["cer"]["delta"], -0.125)
            self.assertEqual(comparison["baseline_report_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertIssue("baseline_corpus_mismatch"):
                compare_reports(path, dict(report, corpus_sha256="changed"))
            with self.assertIssue("baseline_contacts_mismatch"):
                compare_reports(path, dict(report, voice_enrolled_speakers_sha256="other-enrollment"))
            for wav_sha in ("e" * 64, ""):
                with self.subTest(wav_sha=wav_sha), self.assertIssue("baseline_wav_mismatch", case="sample"):
                    compare_reports(path, dict(report, cases={"sample": dict(row, normalized_wav_sha256=wav_sha)}))
            path.write_text(json.dumps(dict(baseline, scope="acceptance")))
            with self.assertIssue("baseline_scope_mismatch"):
                compare_reports(path, report)

    def test_comparison_rejects_any_reused_baseline_recording(self):
        baseline = {"version": REPORT_VERSION, "scope": "evaluation", "corpus_sha256": "test-corpus", "voice_enrolled_speakers_sha256": None,
                    "cases": {key: {"recording_binding_sha256": digit * 64, "normalized_wav_sha256": (digit + "e") * 32}
                              for key, digit in (("first", "a"), ("second", "b"))}}
        current = deepcopy(baseline)
        current["cases"]["first"]["recording_binding_sha256"] = "c" * 64
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.json"
            path.write_text(json.dumps(baseline))
            with self.assertIssue("reused_baseline_recording", case="first"):
                compare_reports(path, baseline)
            with self.assertIssue("reused_baseline_recording", case="second"):
                compare_reports(path, current)
            del baseline["cases"]["second"]["recording_binding_sha256"]
            path.write_text(json.dumps(baseline))
            with self.assertIssue("invalid_baseline_bindings"):
                compare_reports(path, current)

    def test_comparison_freezes_the_confirmation_utterance_for_each_enrollment_trial(self):
        def trial(start, end, sample_start, sample_end):
            return {"speaker": "speaker-a", "status": "registered",
                    "confirmation": {"start_ms": start, "end_ms": end, "outcome": "same"},
                    "sample": {"start_ms": sample_start, "end_ms": sample_end, "outcome": "same",
                               "disjoint_from_confirmation": True}}

        def report(binding, trials):
            row = {"status": "succeeded", "time": {"audio_ms": 10_000}, "enrollment": {},
                   "diarization": diarization([], [])[0], "recording_binding_sha256": binding * 64,
                   "normalized_wav_sha256": "f" * 64, "enrollment_trials": trials,
                   "asr": {"reference_chars": 1, "edit_count": 0,
                           "speaker_attributed_reference_chars": 1, "speaker_attributed_edit_count": 0}}
            return {"version": REPORT_VERSION, "scope": "diagnostic", "corpus_sha256": "fixed",
                    "voice_profile": None, "voice_enrolled_speakers_sha256": None,
                    "total": summarize([row], False), "cases": {"meeting": row},
                    "by_scenario": {}, "by_distance_cm": {}, "by_device": {}, "by_device_distance": {}}

        first = trial(100, 1500, 4300, 6700)
        second = trial(2000, 4000, 6900, 9800)
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory) / "baseline.json"
            baseline.write_text(json.dumps(report("a", [first, second])))
            unchanged = report("b", [trial(2000, 4000, 7100, 9850), trial(100, 1500, 4900, 8100)])
            self.assertEqual(compare_reports(baseline, unchanged)["total"]["enrollment_usable_rate"]["delta"], 0)
            changed_utterance = report("b", [trial(2100, 4150, 7100, 9850), first])
            with self.assertIssue("baseline_trial_mismatch", case="meeting"):
                compare_reports(baseline, changed_utterance)
            for start, end in ((False, 4000), (2000, 10_001)):
                invalid = report("a", [first, trial(start, end, 6900, 9800)])
                baseline.write_text(json.dumps(invalid))
                with self.assertIssue("invalid_trial_confirmation", case="meeting"):
                    compare_reports(baseline, unchanged)

    def test_enrollment_overlap_checks_registered_sample_boundaries(self):
        counts = score_enrollment_samples([(100, 180), (185, 300)], 500, [(180, 200), (250, 350)])
        self.assertEqual(counts, {"registered_samples": 2, "overlapping_samples": 1, "sample_ms": 195, "overlap_ms": 65})

    def test_active_enrollments_require_current_consent_assignment_and_vector(self):
        with temporary_postgres() as db:
            db.execute("""
                CREATE TEMP TABLE voiceprint_enrollment (voiceprint_enrollment_id text, recording text, tenant_id text, owner_user_id text,
                    assignment text, assignment_revision bigint, contact text, consent_epoch bigint,
                    start_ms bigint, end_ms bigint, status text, deleted boolean,
                    speaker_model_id text, speaker_model_revision text, quality_revision text);
                CREATE TEMP TABLE contact (contact_id text, tenant_id text, status text, deleted boolean,
                    voice_authorized_at bigint, voice_consent_epoch bigint);
                CREATE TEMP TABLE speaker_assignment (speaker_assignment_id text, tenant_id text, recording text,
                    contact text, revision bigint, deleted boolean);
                CREATE TEMP TABLE voiceprint_embedding (voiceprint_embedding_id text, enrollment text, tenant_id text, vector_encoding text, deleted boolean);
                INSERT INTO voiceprint_enrollment VALUES ('sample','r','t','u','a',1,'c',1,100,200,'registered',FALSE,'cam','v1','quality-v1');
                INSERT INTO contact VALUES ('c','t','active',FALSE,100,1);
                INSERT INTO speaker_assignment VALUES ('a','t','r','c',1,FALSE);
                INSERT INTO voiceprint_embedding VALUES ('vector','sample','t','aesgcm_l2_f32le_v1',FALSE);
            """)
            scope = ("r", "t", "u")
            self.assertEqual(read_active_enrollments(db, scope), {"sample": (100, 200)})
            self.assertEqual(read_enrollment_gallery(db, scope), [
                {"voiceprint_enrollment_id": "sample", "voiceprint_embedding_id": "vector", "contact": "c", "start_ms": 100,
                 "end_ms": 200, "speaker_model_id": "cam", "speaker_model_revision": "v1", "quality_revision": "quality-v1"},
            ])
            self.assertEqual(read_active_enrollments(db, ("r", "other", "u")), {})
            self.assertEqual(read_active_enrollments(db, ("r", "t", "other")), {})
            for change in ("UPDATE contact SET voice_authorized_at = NULL",
                           "UPDATE contact SET voice_authorized_at = 0",
                           "UPDATE contact SET voice_consent_epoch = 3",
                           "UPDATE speaker_assignment SET revision = 2",
                           "UPDATE voiceprint_embedding SET deleted = TRUE",
                           "UPDATE voiceprint_embedding SET vector_encoding = 'unknown'"):
                with self.subTest(change=change):
                    db.execute("SAVEPOINT active_enrollments")
                    db.execute(change)
                    self.assertEqual(read_active_enrollments(db, scope), {})
                    db.execute("ROLLBACK TO active_enrollments")
                    db.execute("RELEASE active_enrollments")

    def test_enrollment_reference_distinguishes_overlap_turns_and_wrong_speaker(self):
        truth = [segment(0, 2500, "a"), segment(1800, 5200, "b"), segment(5500, 8000, "a")]
        checks = {
            (1500, 2700): ("mixed", 700),
            (3000, 7500): ("multiple_speakers", 0),
            (2750, 5000): ("different", 0),
            (5600, 7800): ("same", 0),
            (8000, 10000): ("insufficient_reference", 0),
        }
        for bounds, expected in checks.items():
            with self.subTest(bounds=bounds):
                score = reference_voice(truth, *bounds, "a", 1800)
                self.assertEqual((score["outcome"], score["overlap_ms"]), expected)

    def test_enrollment_trial_rates_include_failed_and_unscheduled_confirmations(self):
        trials = [
            {"status": "registered", "confirmation": {"outcome": "same"},
             "sample": {"outcome": "same", "disjoint_from_confirmation": True}},
            {"status": "registered", "confirmation": {"outcome": "same"},
             "sample": {"outcome": "different", "disjoint_from_confirmation": True}},
            {"status": "registered", "confirmation": {"outcome": "mixed"},
             "sample": {"outcome": "same", "disjoint_from_confirmation": True}},
            {"status": "failed", "confirmation": {"outcome": "same"}},
            {"status": "not_scheduled", "confirmation": {"outcome": "same"}},
        ]
        stats = summarize_enrollment_trials(trials)
        self.assertEqual(stats["usable_rate"], 1 / 5)
        self.assertEqual(stats["wrong_speaker_rate"], 1 / 3)
        self.assertEqual(stats["usable_with_disjoint_confirmation"], 1)
        self.assertEqual(stats["status_failed"], 1)
        self.assertEqual(stats["status_not_scheduled"], 1)

    def test_identity_requires_a_configured_decision_and_preserves_unresolved_trials(self):
        parameters = dict(speaker_model_id="cam", speaker_model_revision="rev-1", review_threshold=0.3,
                          candidate_threshold=0.6, match_margin=0.08)
        gallery = "a" * 64
        matches = [
            dict(parameters, speaker_label=label, status=status, contact=contact, match_profile=profile,
                 gallery_sha256=gallery, gallery_versions=1, scored=True, failure_code=None)
            for label, status, contact, profile in [
                ("0", "candidate", "c1", "profile-a"), ("1", "candidate", "c1", "profile-a"),
                ("2", "unknown", "c1", "profile-a"), ("3", "reference", "c1", None),
                ("4", "review", "c2", "profile-a"), ("5", "candidate", "c2", "profile-a"),
            ]
        ]
        voice = {"profile": "profile-a", "contacts": {"a": "c1", "d": "c2"}}
        mapping = dict(zip("abcde", "01234"))
        reference = [segment(i, i + 1, name) for i, name in enumerate(mapping)]
        probes = [{"speaker_label": label, "reference_speaker": alias} for alias, label in mapping.items()]
        counts, reasons, applied, digest, profiled = score_identity(matches, voice, mapping, reference, probes)
        self.assertEqual(set(profiled), {"0", "1", "2", "4"})
        self.assertEqual(applied, tuple(parameters.values()))
        self.assertEqual(digest, gallery)
        self.assertEqual(dict(counts), {
            "known": 2, "unknown": 3, "known_correct": 1, "known_unresolved": 1,
            "unknown_misidentified": 1, "unknown_rejected": 1, "unknown_review": 1, "unmapped_candidates": 1,
            "known_profiled": 1, "unknown_profiled": 3,
        })
        self.assertEqual(reasons, {"known": {"similarity_only": 1}, "unknown": {}})
        flagged = [dict(row, failure_code="recorder.voice_single_source_lead") if row["status"] != "unknown" else row
                   for row in matches]
        self.assertEqual(score_identity(flagged, voice, mapping, reference, probes), (counts, reasons, applied, digest, profiled))
        flagged[1]["failure_code"] = "recorder.voice_match_stale"
        stale, _, _, _, _ = score_identity(flagged, voice, mapping, reference, probes)
        self.assertEqual(stale["unknown_unresolved"], 1)
        without_score = [dict(matches[0], scored=False), *matches[1:]]
        _, reasons, _, _, profiled = score_identity(without_score, voice, mapping, reference, probes)
        self.assertNotIn("0", profiled)
        self.assertEqual(reasons["known"], {"decision_unavailable": 1, "similarity_only": 1})
        with self.assertIssue("profile_mismatch"):
            score_identity(matches, dict(voice, profile="other"), mapping, reference, probes)
        for change, error in (
            ({"review_threshold": 0.4}, "mixed_recording_profiles"),
            ({"review_threshold": None}, "missing_profile_parameters"),
            ({"gallery_sha256": None, "gallery_versions": 0}, "missing_gallery_receipt"),
            ({"gallery_sha256": "b" * 64}, "unstable_gallery"),
            ({"gallery_versions": 2}, "unstable_gallery"),
        ):
            with self.subTest(change=change), self.assertIssue(error):
                score_identity([*matches[:4], dict(matches[4], **change), matches[5]], voice, mapping, reference, probes)

    def test_probe_scoring_uses_the_selected_interval_and_reports_unproven_receipts(self):
        reference = [segment(0, 8000, "a"), segment(10_000, 14_000, "b"), segment(11_000, 12_000, "c")]
        candidates = [
            {"segment_id": "first", "start_ms": 100, "end_ms": 3300},
            {"segment_id": "selected", "start_ms": 10_000, "end_ms": 14_000},
        ]
        row = dict(speaker_label="label", scored=True, failure_code=None,
                   finished_at=1, probe_segment="selected", probe_candidates=json.dumps(candidates))
        mapping = {"a": "label"}
        mixed = score_voice_match_probes([row], mapping, reference, 14_000)
        warned = dict(row, status="candidate", failure_code="recorder.voice_single_source_lead")
        self.assertEqual(score_voice_match_probes([warned], mapping, reference, 14_000), mixed)
        reviewed = dict(row, status="reference", failure_code="recorder.voice_review_disagreement")
        self.assertEqual(score_voice_match_probes([reviewed], mapping, reference, 14_000), mixed)
        self.assertEqual(score_voice_match_probes([dict(reviewed, status="candidate")], mapping, reference, 14_000), [])
        disputed = dict(reviewed, failure_code="recorder.voice_reference_conflict")
        self.assertEqual(score_voice_match_probes([disputed], mapping, reference, 14_000), mixed)
        self.assertEqual(score_voice_match_probes([dict(disputed, status="candidate")], mapping, reference, 14_000), [])
        with self.assertIssue("match_selection_mismatch"):
            require_verified_match_selections([dict(disputed, source_enrollment="sample", contact="c",
                                                   selection_versions=1, selection_sha256="a" * 64)], 14_000)
        with self.assertIssue("match_selection_mismatch"):
            require_verified_match_selections([dict(warned, source_enrollment="sample", contact="c",
                                                   selection_versions=1, selection_sha256="a" * 64)], 14_000)
        self.assertEqual(mixed, [{"speaker_label": "label", "start_ms": 10_000, "end_ms": 14_000,
                                  "outcome": "mixed", "overlap_ms": 1000}])
        self.assertEqual(score_voice_match_probes([row], mapping, reference[:2], 14_000)[0]["outcome"], "different")
        self.assertEqual(score_voice_match_probes([row], {}, reference[:2], 14_000)[0]["outcome"], "speaker_not_mapped")
        for missing in (dict(row, finished_at=None), dict(row, probe_candidates=json.dumps(candidates * 2))):
            self.assertEqual(score_voice_match_probes([missing], mapping, reference, 14_000),
                             [{"speaker_label": "label", "outcome": "missing_evidence"}])

    def test_identity_scores_each_long_gap_probe_against_the_voice_in_that_interval(self):
        reference = [segment(0, 3000, "a"), segment(310_000, 313_000, "new"),
                     segment(620_000, 622_500, "a"), segment(625_000, 628_000, "a"),
                     segment(626_000, 627_000, "new")]
        hypothesis = [segment(0, 3000, "first"), segment(310_000, 313_000, "middle"),
                      segment(620_000, 622_500, "late"), segment(625_000, 628_000, "mixed")]
        _, mapping, _ = diarization(reference, hypothesis)
        self.assertNotIn("late", mapping.values())
        voice = {"profile": "profile-a", "contacts": {"a": "contact-a"}}
        matches = [
            dict(speaker_label=label, status="unknown" if label == "middle" else "candidate", contact="contact-a",
                 match_profile=voice["profile"], speaker_model_id="cam", speaker_model_revision="rev-1",
                 review_threshold=0.3, candidate_threshold=0.6, match_margin=0.08,
                 gallery_sha256="a" * 64, gallery_versions=1, scored=True, failure_code=None,
                 finished_at=4000, probe_segment=label,
                 probe_candidates=json.dumps([{"segment_id": label, "start_ms": start, "end_ms": end}]))
            for label, start, end in (("first", 0, 3000), ("middle", 310_000, 313_000),
                                      ("late", 620_000, 622_500), ("mixed", 625_000, 628_000))
        ]

        def score():
            probes = score_voice_match_probes(matches, mapping, reference, 630_000)
            counts, _, _, _, assessed = score_identity(matches, voice, mapping, reference, probes)
            self.assertEqual(set(assessed), {"first", "middle", "late"})
            self.assertEqual(counts["unknown_rejected"], 1)
            self.assertEqual(counts["unmapped_candidates"], 1)
            self.assertEqual(probes[-1]["outcome"], "mixed")
            return counts, assessed["late"]

        counts, later_outcome = score()
        self.assertEqual(counts["known_correct"], 2)
        self.assertEqual(later_outcome, "correct")
        matches[2]["contact"] = "wrong-contact"
        counts, later_outcome = score()
        self.assertEqual(counts["known_correct"], 1)
        self.assertEqual(counts["known_misidentified"], 1)
        self.assertEqual(later_outcome, "misidentified")

    def test_long_gap_evidence_requires_distinct_windows_without_shared_speech(self):
        windows = [(0, 300_000, 0, 302_000), (300_000, 620_000, 298_000, 620_000)]
        probes = [
            dict(speaker_label="first", reference_speaker="a", start_ms=1000, end_ms=4000, identity_outcome="correct"),
            dict(speaker_label="last", reference_speaker="a", start_ms=610_000, end_ms=613_000, identity_outcome="misidentified"),
        ]
        reference = [segment(1000, 4000, "a"), segment(610_000, 613_000, "a")]

        def collect(segments=reference, items=probes):
            return long_gap_identity_evidence(None, ("r", "tenant", "owner"), items, segments, {"a": "contact-a"}, [], 620_000, True)[1]

        with patch("evaluate_recordings.read_analysis_windows", return_value=windows) as receipt:
            pair, = collect()
            self.assertEqual(pair["gap_ms"], 606_000)
            self.assertEqual([probe["window"] for probe in pair["probes"]], [0, 1])
            self.assertEqual(pair["probes"][1]["identity_outcome"], "misidentified")
            pair, = collect([*reference, segment(299_000, 301_000, "b")])
            self.assertEqual(pair["unshared_boundary"], {"after_window": 0, "input_overlap_ms": [298_000, 302_000],
                                                         "shared_reference_speakers": ["b"]})
            self.assertEqual(collect([*reference, segment(299_000, 301_000, "a"), segment(299_000, 301_000, "b")]), [])
            self.assertEqual(collect(items=[probes[0], dict(probes[1], start_ms=299_000, end_ms=302_500)]), [])
            self.assertEqual(collect(items=[probes[0], dict(probes[1], start_ms=5000, end_ms=8000)]), [])
            self.assertEqual(collect(items=[probes[0], dict(probes[1], speaker_label="first")]), [])
            receipt.return_value = []
            self.assertEqual(collect(), [])
            receipt.return_value = [(0, 300_000, 0, 302_000), (300_000, 600_000, 298_000, 602_000),
                                    (600_000, 620_000, 598_000, 620_000)]
            first_shared = segment(299_000, 301_000, "a")
            last_shared = segment(599_000, 601_000, "a")
            self.assertEqual(collect([*reference, first_shared, last_shared]), [])
            pair, = collect([*reference, first_shared])
            self.assertEqual(pair["unshared_boundary"], {"after_window": 1, "input_overlap_ms": [598_000, 602_000],
                                                         "shared_reference_speakers": []})
            self.assertEqual([probe["window"] for probe in pair["probes"]], [0, 2])
            receipt.return_value = [(0, 300_000, 0, 300_000), (300_000, 620_000, 300_000, 620_000)]
            pair, = collect([*reference, first_shared])
            self.assertEqual(pair["unshared_boundary"], {"after_window": 0, "input_overlap_ms": [300_000, 300_000],
                                                         "shared_reference_speakers": []})

    def test_identity_rates_are_undefined_for_a_group_without_profiled_decisions(self):
        row = {
            "identity": Counter(known=2, known_profiled=2, known_correct=1, known_review=1,
                                unknown=3, unknown_profiled=0, unknown_unresolved=3),
            "identity_unresolved_reasons": {"known": {}, "unknown": {"speaker_not_mapped": 3}},
            "diarization": Counter(), "asr": {"reference_chars": 0, "edit_count": 0,
                                            "speaker_attributed_reference_chars": 0, "speaker_attributed_edit_count": 0},
            "enrollment": Counter(), "time": dict.fromkeys(("inference_ms", "save_to_result_ms", "upload_to_result_ms")),
            "status": "succeeded",
        }
        scores = summarize([row], True)["identity"]
        self.assertEqual(scores["known_profile_coverage"], 1)
        self.assertEqual(scores["known_candidate_accuracy"], 0.5)
        self.assertEqual(scores["unknown_profile_coverage"], 0)
        self.assertIsNone(scores["unknown_misidentification_rate"])
        self.assertIsNone(scores["unknown_rejection_rate"])
        self.assertEqual(scores["candidate_precision"], 1)
        row["identity"].update(unmapped_candidates=1)
        scores = summarize([row], True)["identity"]
        self.assertEqual(scores["candidate_count"], 2)
        self.assertEqual(scores["candidate_precision"], 0.5)
        self.assertEqual(scores["unresolved_reasons"]["unknown"], {"speaker_not_mapped": 3})
        del row["identity"]["known_correct"], row["identity"]["unmapped_candidates"]
        self.assertIsNone(summarize([row], True)["identity"]["candidate_precision"])

    def test_identity_breaks_down_why_each_speaker_received_no_calibrated_decision(self):
        evidence = [
            dict(speaker_label="short", status="unknown", match_profile=None, scored=False,
                 gallery_versions=0, failure_code="recorder.voice_sample_unavailable"),
            dict(speaker_label="empty", status="unknown", match_profile=None, scored=False,
                 gallery_versions=0, failure_code="recorder.voice_gallery_empty"),
            dict(speaker_label="low-quality", status="skipped", match_profile=None, scored=False,
                 gallery_versions=0, failure_code="recorder.voice_sample_low_quality"),
        ]
        mapping = {"a": "short", "b": "empty", "c": "low-quality", "e": "missing-receipt"}
        reference = [segment(i, i + 1, name) for i, name in enumerate("abcde")]
        voice = {"profile": "expected", "contacts": {"a": "known-a", "d": "known-d"}}
        counts, reasons, _, _, profiled = score_identity(evidence, voice, mapping, reference, [])
        self.assertEqual(profiled, {})
        self.assertEqual(reasons["known"], {"recorder.voice_sample_unavailable": 1, "speaker_not_mapped": 1})
        self.assertEqual(reasons["unknown"], {"recorder.voice_gallery_empty": 1,
                                              "recorder.voice_sample_low_quality": 1, "match_record_missing": 1})
        for group in reasons:
            self.assertEqual(sum(reasons[group].values()), counts[f"{group}_unresolved"])

    def test_identity_report_records_applied_profile_and_rejects_mixed_parameters(self):
        labels = [segment(0, 2400, "a", "甲")]
        hypothesis = [segment(0, 2400, "0", "甲")]
        cases = {name: {"segments": labels, "duration_ms": 2500, "scenarios": ["single"],
                        "distance_cm": 100, "device": device} for name, device in (("first", "mic"), ("second", "phone"))}
        run = {"voice": {"profile": "profile-a", "contacts": {"a": "c1"}},
               "recordings": {"first": {"id": "r1"}, "second": {"id": "r2"}}}
        gallery = "a" * 64
        normalized = {"r1": "b" * 64, "r2": "c" * 64}
        evidence = {name: dict(speaker_label="0", status="reference", contact="c1", match_profile=None,
                               speaker_model_id="cam", speaker_model_revision="v1",
                               review_threshold=None, candidate_threshold=None, match_margin=None,
                               gallery_sha256=gallery, gallery_versions=1, scored=True, failure_code=None, finished_at=4000,
                               probe_segment="selected", probe_candidates='[{"segment_id":"selected","start_ms":0,"end_ms":2400}]')
                    for name in ("r1", "r2")}

        def model_result(_db, binding, _sample, **_):
            return (binding["id"], "tenant", "owner"), {
                "status": "succeeded",
                "normalized_wav_sha256": normalized[binding["id"]],
                "time": {"audio_ms": 2500, "inference_ms": 100, "save_to_result_ms": 200, "upload_to_result_ms": None},
            }, hypothesis, [evidence[binding["id"]]]

        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "sample.dsn"
            with patch("evaluate_recordings.read_snapshot"):
                with (
                    patch("evaluate_recordings.load_inputs", return_value=(cases, run, "digest", None, ZoneInfo("UTC"))),
                    patch("evaluate_recordings.read_recording", side_effect=model_result),
                    patch("evaluate_recordings.read_active_enrollments", return_value={}),
                ):
                    with self.assertIssue("no_profiled_decisions") as failure:
                        evaluate(db_path, None, None)
                    self.assertEqual(failure.exception.context["reasons"]["known"]["similarity_only"], 2)
                    evidence["r1"].update(status="candidate", match_profile="profile-a",
                                          review_threshold=0.3, candidate_threshold=0.6, match_margin=0.08)
                    report = evaluate(db_path, None, None)
                    self.assertEqual(report["voice_profile_parameters"], {
                        "speaker_model_id": "cam", "speaker_model_revision": "v1",
                        "review_threshold": 0.3, "candidate_threshold": 0.6, "match_margin": 0.08,
                    })
                    self.assertEqual(report["total"]["identity"]["known_profile_coverage"], 0.5)
                    self.assertEqual(report["total"]["identity"]["known_candidate_accuracy"], 0.5)
                    self.assertEqual(report["by_device_distance"]["mic"]["100"]["identity"]["candidate_precision"], 1)
                    self.assertIsNone(report["by_device_distance"]["phone"]["100"]["identity"]["candidate_precision"])
                    self.assertEqual(report["cases"]["first"]["voice_gallery_sha256"], gallery)
                    self.assertEqual(report["cases"]["second"]["voice_gallery_sha256"], gallery)
                    self.assertEqual(report["cases"]["second"]["normalized_wav_sha256"], "c" * 64)
                    normalized["r2"] = normalized["r1"]
                    with self.assertIssue("duplicate_wav", case="second", other="first"):
                        evaluate(db_path, None, None)
                    normalized["r2"] = "c" * 64
                    prior = Path(directory) / "baseline.json"
                    prior.write_text(json.dumps(dict(report, version=REPORT_VERSION - 1)))
                    with self.assertIssue("baseline_corpus_mismatch"):
                        compare_reports(prior, report)
                    baseline = deepcopy(report)
                    baseline["cases"]["first"]["recording_binding_sha256"] = "1" * 64
                    baseline["cases"]["second"]["recording_binding_sha256"] = "2" * 64
                    prior.write_text(json.dumps(baseline))
                    evidence["r1"]["candidate_threshold"] = 0.62
                    differences = compare_reports(prior, evaluate(db_path, None, None))
                    self.assertEqual(differences["baseline_voice_profile_parameters"], report["voice_profile_parameters"])
                    evidence["r2"].update(status="unknown", failure_code="recorder.voice_gallery_empty", scored=False)
                    differences = compare_reports(prior, evaluate(db_path, None, None))
                    reasons = differences["by_device_distance"]["phone"]["100"]["unresolved_reasons"]["known"]
                    self.assertEqual(reasons["similarity_only"], {"before": 1, "after": 0, "delta": -1})
                    self.assertEqual(reasons["recorder.voice_gallery_empty"], {"before": 0, "after": 1, "delta": 1})
                    evidence["r2"].update(status="reference", failure_code=None, scored=True)
                    invalid_reasons = deepcopy(baseline)
                    invalid_reasons["total"]["identity"]["unresolved_reasons"]["known"]["similarity_only"] = -1
                    prior.write_text(json.dumps(invalid_reasons))
                    with self.assertIssue("invalid_unresolved_counts"):
                        compare_reports(prior, report)
                    prior.write_text(json.dumps(baseline))
                    evidence["r1"]["gallery_sha256"] = "b" * 64
                    with self.assertIssue("baseline_match_gallery_mismatch"):
                        compare_reports(prior, evaluate(db_path, None, None))
                    evidence["r1"]["gallery_sha256"] = gallery
                    run["voice"]["contacts"]["a"] = "c2"
                    with self.assertIssue("baseline_contacts_mismatch"):
                        compare_reports(prior, evaluate(db_path, None, None))
                    run["voice"]["contacts"]["a"] = "c1"
                    missing_gallery = deepcopy(baseline)
                    del missing_gallery["cases"]["second"]["voice_gallery_sha256"]
                    prior.write_text(json.dumps(missing_gallery))
                    with self.assertIssue("baseline_match_gallery_mismatch"):
                        compare_reports(prior, report)
                    prior.write_text(json.dumps(dict(baseline, voice_profile_parameters=None)))
                    with self.assertIssue("missing_baseline_profile"):
                        compare_reports(prior, report)
                    evidence["r2"].update(status="candidate", match_profile="profile-a",
                                          review_threshold=0.3, candidate_threshold=0.7, match_margin=0.08)
                    with self.assertIssue("mixed_run_profiles"):
                        evaluate(db_path, None, None)

    def test_manifest_rejects_missing_run_bindings_and_unconsented_reference_speakers(self):
        sample = {
            "id": "smoke", "source_sha256": "a" * 64, "duration_ms": 500, "recorded_on": "2026-12-11",
            "scenarios": ["single"], "environment": "合成环境", "device": "合成源", "distance_cm": 100,
            "participants": {"a": "consent-synthetic"}, "segments": [segment(50, 100, "a", "甲")],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus, run = root / "corpus.json", root / "run.json"
            corpus.write_text(json.dumps({"version": 1, "cases": [sample]}))
            run.write_text(json.dumps({"version": 1, "recordings": {}}))
            with self.assertIssue("incomplete_run"):
                load_inputs(corpus, run)
            binding = {"id": "rec_" + "a" * 32, "enrollment_source_id": "rec_" + "b" * 32}
            run.write_text(json.dumps({"version": 1, "recordings": {"smoke": binding}}))
            self.assertEqual(load_inputs(corpus, run)[0]["smoke"], sample)
            self.assertEqual(load_inputs(corpus, run)[1]["recordings"]["smoke"], binding)
            with self.assertIssue("unexpected_enrollment_source"):
                evaluate(root / "unused.dsn", corpus, run)
            binding["enrollment_source_id"] = "invalid"
            run.write_text(json.dumps({"version": 1, "recordings": {"smoke": binding}}))
            with self.assertIssue("invalid_enrollment_source"):
                load_inputs(corpus, run)
            del binding["enrollment_source_id"]
            run.write_text(json.dumps({"version": 1, "recordings": {"smoke": binding}}))
            sample["segments"][0]["speaker"] = "b"
            corpus.write_text(json.dumps({"version": 1, "cases": [sample]}))
            with self.assertIssue("invalid_segment"):
                load_inputs(corpus, run)
            sample["participants"]["b"] = "consent-synthetic-b"
            sample["segments"].append(segment(50, 100, "a", "乙"))
            corpus.write_text(json.dumps({"version": 1, "cases": [sample]}))
            self.assertEqual(load_inputs(corpus, run)[0]["smoke"]["segments"], sample["segments"])
            sample["segments"].append(segment(50, 100, "a", "修订文本"))
            corpus.write_text(json.dumps({"version": 1, "cases": [sample]}))
            with self.assertIssue("duplicate_segment"):
                load_inputs(corpus, run)

    def test_prepares_saved_capture_and_file_with_independent_annotations(self):
        capture_id, file_id = "rec_" + "a" * 32, "rec_" + "b" * 32
        capture_time = int(datetime(2026, 12, 11, 16, 30, tzinfo=timezone.utc).timestamp() * 1000)
        metadata = {
            "environment": "测试会议室", "device": "测试设备", "distance_cm": 100, "scenarios": ["single"],
            "participants": {"a": "consent-fixture"}, "segments": [segment(10, 500, "a", "独立参考")],
        }
        samples = [dict(metadata, id="capture"), dict(metadata, id="file", recorded_on="2026-12-09")]
        info = {capture_id: {
            "tenant_id": "tenant", "owner_user_id": "owner", "status": "queued", "recorded_at": capture_time,
            "source_sha256": "a" * 64, "wav_sha256": "a" * 64, "saved_at": capture_time + 1000, "duration_ms": 800,
        }}
        info[file_id] = dict(info[capture_id], recorded_at=None, source_sha256="b" * 64, wav_sha256="c" * 64, duration_ms=900)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            draft_path, corpus_path, run_path = (root / name for name in ("draft.json", "corpus.json", "run.json"))
            run_path.write_text(json.dumps({"version": 1, "recordings": {
                "capture": {"id": capture_id}, "file": {"id": file_id, "capture_source_id": capture_id},
            }}))

            def prepare():
                draft_path.write_text(json.dumps({"version": 1, "time_zone": "Asia/Shanghai", "cases": samples}))
                return prepare_corpus(root / "unused.dsn", draft_path, run_path)

            with (
                patch("evaluate_recordings.read_snapshot"),
                patch("evaluate_recordings.read_recording_info", side_effect=lambda db, key: info[key]),
                patch("evaluate_recordings.audio_evidence") as verify_audio,
                patch("evaluate_recordings.read_voice_match_evidence") as read_voice,
            ):
                prepared = prepare()
                self.assertEqual(verify_audio.call_count, 2)
                read_voice.assert_not_called()
                corpus_path.write_text(json.dumps(prepared))
                cases, bindings, *_ = load_inputs(corpus_path, run_path)
                self.assertEqual(bindings["recordings"]["file"]["capture_source_id"], capture_id)
                self.assertEqual(cases["capture"], dict(samples[0], source_sha256="a" * 64, duration_ms=800, recorded_on="2026-12-12"))
                self.assertEqual(cases["file"], dict(samples[1], source_sha256="b" * 64, duration_ms=900))

                samples[0]["recorded_on"] = "2026-12-11"
                with self.assertIssue("recording_date_mismatch", zone="Asia/Shanghai", day=date(2026, 12, 12)):
                    prepare()
                del samples[0]["recorded_on"]
                del samples[1]["recorded_on"]
                with self.assertIssue("missing_recording_date", case="file"):
                    prepare()
                samples[1]["recorded_on"] = "2026-12-09"
                samples[0]["source_sha256"] = "d" * 64
                with self.assertIssue("manifest_audio_mismatch"):
                    prepare()
                del samples[0]["source_sha256"]
                info[file_id]["owner_user_id"] = "another-owner"
                with self.assertIssue("mixed_owners"):
                    prepare()
                info[file_id]["owner_user_id"] = "owner"
                info[file_id]["wav_sha256"] = info[capture_id]["wav_sha256"]
                with self.assertIssue("duplicate_wav"):
                    prepare()

    def test_recording_coverage_uses_annotations_days_duration_and_distance(self):
        voice = {"profile": "profile-a", "contacts": {"a": "contact-a"}}
        samples = {
            "one": {"segments": [segment(0, 50, "a", "甲")], "recorded_on": "2026-12-11",
                    "duration_ms": 10_000, "distance_cm": 100, "scenarios": ["long-session", "three-overlap", "next-day"]},
            "rounds": {"segments": [segment(0, 50, "a", "甲"), segment(50, 100, "b", "乙"), segment(100, 150, "c", "丙")],
                       "recorded_on": "2026-W50-5", "duration_ms": 10_000, "distance_cm": 200, "scenarios": []},
            "overlap": {"segments": [segment(0, 50, "b", "乙"), segment(45, 90, "c", "丙"), segment(100, 150, "d", "丁")],
                        "recorded_on": "2026-12-12", "duration_ms": 30 * 60_000 - 1, "distance_cm": 299,
                        "scenarios": ["office-noise"]},
        }
        partial = corpus_coverage(samples, voice)
        self.assertEqual(partial["missing"], ["cross-day", "long-session", "distance-endpoints"])
        self.assertEqual(partial["supported_cases"]["single"], ["one"])
        self.assertEqual(partial["supported_cases"]["three-turns"], ["rounds"])
        self.assertEqual(partial["supported_cases"]["three-overlap"], ["overlap"])
        self.assertEqual(partial["supported_cases"]["new-person"], ["overlap", "rounds"])
        self.assertEqual(partial["distance_samples_cm"], {"100": ["one"], "300": []})
        samples["rounds"]["recorded_on"] = "2026-12-12"
        samples["overlap"].update(duration_ms=30 * 60_000, distance_cm=300)
        full = corpus_coverage(samples, voice)
        self.assertEqual(full["missing"], [])
        self.assertEqual(full["supported_cases"]["cross-day"], ["one", "rounds"])
        self.assertEqual(full["supported_cases"]["long-session"], ["overlap"])
        self.assertEqual(full["supported_cases"]["distance-endpoints"], ["one", "overlap"])

        diagnostic = corpus_coverage(samples, None, diagnostic=True)
        self.assertEqual(diagnostic["supported_cases"]["cross-day"], [])
        self.assertIn("cross-day", diagnostic["missing"])
        for scenario in ("single", "three-turns", "three-overlap", "long-session", "distance-endpoints"):
            self.assertEqual(diagnostic["supported_cases"][scenario], full["supported_cases"][scenario])

    def test_full_acceptance_requires_coverage_upload_times_and_both_identity_groups(self):
        samples = {
            "one": {"segments": [segment(0, 3000, "a", "甲")], "recorded_on": "2026-12-11",
                    "duration_ms": 10_000, "distance_cm": 100, "scenarios": [], "device": "mic"},
            "rounds": {"segments": [segment(0, 3000, "a", "甲"), segment(3000, 6000, "b", "乙"), segment(6000, 9000, "c", "丙")],
                       "recorded_on": "2026-12-11", "duration_ms": 10_000, "distance_cm": 300, "scenarios": [], "device": "mic"},
            "overlap": {"segments": [segment(0, 3500, "a", "甲"), segment(3000, 6000, "b", "乙"), segment(6000, 9000, "c", "丙"),
                                     segment(620_000, 623_000, "a", "甲后来又讲了一次")],
                        "recorded_on": "2026-12-12", "duration_ms": 30 * 60_000, "distance_cm": 100,
                        "scenarios": ["office-noise"], "device": "mic"},
            "new": {"segments": [segment(0, 2500, "d", "丁")], "recorded_on": "2026-12-12",
                    "duration_ms": 10_000, "distance_cm": 300, "scenarios": [], "device": "mic"},
        }
        for key, sample in samples.items():
            sample["id"] = key
        contacts = {alias: "contact-" + alias for alias in "abc"}
        evaluation_id = "ab" * 32
        profile_key = "campp-" + evaluation_id[:24]
        run = {"voice": {"profile": profile_key, "contacts": contacts},
               "recordings": {key: {"id": key} for key in samples}}
        model = {"model_id": "cam", "model_revision": "v1", "quality_version": "capture-span-v1+selection-v1-fixture"}
        calibration = {"version": CALIBRATION_REPORT_VERSION, "status": "passed", "probe_source": "runtime_selected_receipts",
                       "enrollment_vector_source": "runtime_stored_embedding",
                       "reference_corpus_sha256": "5" * 64, "calibration_wav_sha256": ["6" * 64], "evaluation_id": evaluation_id,
                       "validation_wav_sha256": ["7" * 64],
                       **model, "profile": {**model, "key": profile_key, "evaluation_id": evaluation_id,
                                            "review_threshold": 0.3, "candidate_threshold": 0.6, "minimum_gap": 0.08}}
        calibration["limits"] = {"min_cases_per_group": 1, "min_correct_candidate_rate": 0.6, "max_false_candidate_rate": 0.05,
                                 "max_known_rejection_rate": 0.2, "min_unknown_rejection_rate": 0.6}
        groups = [{"device": "mic", "distance_cm": distance,
                   "counts": {"known": {"total": 5, "correct_top_rank": 5, "correct_candidate": 5},
                              "unknown": {"total": unknown, "rejected": unknown}}} for distance, unknown in ((100, 30), (300, 11))]
        stage = {"by_device_distance": groups, "failed_device_distances": [],
                 "totals": {"known": {"total": 10, "correct_top_rank": 10, "correct_candidate": 10},
                            "unknown": {"total": 41, "rejected": 41}}}
        calibration.update(calibration=stage, validation=deepcopy(stage))
        case_hashes = {key: digit * 64 for key, digit in zip(samples, "1234")}
        unknown_calibrated = False
        split_calibrated = False
        later_calibrated = {"a"}
        earlier_samples = {"sample-a": (0, 3000), "sample-b": (3000, 6000), "sample-c": (6000, 9000)}
        enrollment_receipt_ids = {alias: "sample-" + alias for alias in contacts}
        active_samples = earlier_samples.copy()
        later_probes = {"a": (0, 3000), "b": (3500, 6000), "c": (6000, 9000)}
        embeddings = {alias: "embedding-" + alias for alias in contacts}

        def gallery_fingerprint():
            records = [f'"sample-{alias}":"{embeddings[alias]}":"{contacts[alias]}"\n' for alias in sorted(contacts)]
            return hashlib.sha256("".join(records).encode()).hexdigest()

        galleries = dict.fromkeys(samples, gallery_fingerprint())
        calibration["enrollment_gallery_sha256"] = gallery_fingerprint()
        source_owner = "owner"
        source_wav_sha256 = case_hashes["rounds"]
        continuous_capture = {"gap_count": 0, "gap_ms": 0, "longest_continuous_ms": 1_800_000}
        capture_receipt = dict(continuous_capture)
        microphone_cases = {"overlap"}
        capture_owner = "owner"
        capture_wav = case_hashes["overlap"]
        samples["overlap"]["source_sha256"] = capture_wav

        def capture_source(_db, _recording):
            return {
                "status": "succeeded", "source": "microphone", "owner_user_id": capture_owner,
                "tenant_id": "tenant", "source_sha256": samples["overlap"]["source_sha256"], "wav_sha256": capture_wav,
                "duration_ms": samples["overlap"]["duration_ms"],
                "recorded_at": int(datetime(2026, 12, 12, 12, tzinfo=ZoneInfo("Asia/Shanghai")).timestamp() * 1000),
            }

        def enrollment_gallery(_db, scope):
            if scope[0] != "rounds":
                return []
            rows = []
            for enrollment, (start, end) in active_samples.items():
                alias = enrollment.removeprefix("sample-")
                rows.append({"voiceprint_enrollment_id": enrollment, "voiceprint_embedding_id": embeddings[alias],
                             "contact": contacts[alias], "start_ms": start, "end_ms": end, "speaker_model_id": model["model_id"],
                             "speaker_model_revision": model["model_revision"], "quality_revision": model["quality_version"]})
            return rows

        def enrollment_trial(_db, scope, sample, trial, active):
            self.assertEqual(scope[0], "rounds")
            alias = trial["speaker"]
            key = "sample-" + alias
            confirmation_start, confirmation_end = earlier_samples[key]
            start, end = active[key]
            return {"speaker": alias, "status": "registered",
                    "confirmation": {"start_ms": confirmation_start, "end_ms": confirmation_end,
                                     "outcome": "same", "reference_speaker": alias, "overlap_ms": 0},
                    "sample": {"start_ms": start, "end_ms": end, "outcome": "same", "reference_speaker": alias,
                               "overlap_ms": 0, "disjoint_from_confirmation": False},
                    "model": {"speaker_model_id": model["model_id"], "speaker_model_revision": model["model_revision"],
                              "quality_revision": model["quality_version"]}}, enrollment_receipt_ids[alias]

        late_status, late_match_alias = "candidate", "a"
        unknown_status, single_status = "unknown", "candidate"

        def read_result(_db, binding, sample, **_):
            key = binding["id"]
            case_key = key.removeprefix("fresh-")
            hypothesis = sample["segments"]
            if case_key == "overlap" and split_calibrated:
                hypothesis = [*hypothesis[:-1], dict(hypothesis[-1], speaker="late")]
            speakers = sorted({row["speaker"] for row in hypothesis})
            matches = []
            for speaker in speakers:
                reference_alias = "a" if speaker == "late" or speaker not in contacts else speaker
                known = speaker in contacts or speaker == "late"
                calibrated = unknown_calibrated if not known else (
                    sample["recorded_on"] == "2026-12-11" or reference_alias in later_calibrated
                )
                start, end = (later_probes[speaker] if case_key == "overlap"
                              else earlier_samples.get("sample-" + speaker, (0, 2500)))
                matched_alias = late_match_alias if speaker == "late" else reference_alias
                status = {"one": single_status, "new": unknown_status}.get(case_key, "candidate" if known else "unknown")
                if speaker == "late":
                    status = late_status
                row = dict(speaker_label=speaker, status=status,
                           contact=contacts[matched_alias], match_profile=profile_key if calibrated else None,
                           speaker_model_id=model["model_id"], speaker_model_revision=model["model_revision"], review_threshold=0.3,
                           candidate_threshold=0.6, match_margin=0.08, gallery_sha256=galleries[case_key],
                           gallery_versions=1, scored=calibrated, failure_code=None, finished_at=4000,
                           source_enrollment="sample-" + matched_alias, probe_segment="segment-" + speaker,
                           probe_candidates=json.dumps([{"segment_id": "segment-" + speaker, "start_ms": start, "end_ms": end}]),
                           selection_versions=1)
                row["selection_sha256"] = match_selection_sha256(row, sample["duration_ms"])
                matches.append(row)
            evidence = {"source": "file"}
            if key in microphone_cases:
                evidence = {"source": "microphone", "capture_timeline": dict(capture_receipt)}
            if _.get("require_upload_receipt"):
                evidence["first_chunk_received_at"] = 800
            return (key, "tenant", source_owner if key == "rounds" else "owner"), {
                "status": "succeeded", "normalized_wav_sha256": source_wav_sha256 if key == "rounds" else case_hashes[case_key],
                "recorded_on_source": "recorder",
                "audio_evidence": evidence,
                "upload_time_source": "recorder_first_chunk" if _.get("require_upload_receipt") else "client_manifest",
                "time": {"audio_ms": sample["duration_ms"], "inference_ms": 100, "save_to_result_ms": 200, "upload_to_result_ms": 300},
            }, hypothesis, matches

        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "sample.dsn"
            calibration_path = Path(directory) / "calibration-report.json"
            calibration_path.write_text(json.dumps(calibration))

            def full_acceptance():
                return evaluate(db_path, None, None, acceptance=True, calibration_report=calibration_path)

            with (
                patch("evaluate_recordings.read_snapshot"),
                patch("evaluate_recordings.load_inputs", return_value=(samples, run, hashlib.sha256(b"acceptance fixture").hexdigest(),
                                                                        None, ZoneInfo("Asia/Shanghai"))),
                patch("evaluate_recordings.read_recording", side_effect=read_result),
                patch("evaluate_recordings.read_recording_info", side_effect=capture_source),
                patch("evaluate_recordings.audio_evidence", return_value={"source": "microphone", "capture_timeline": continuous_capture}),
                patch("evaluate_recordings.read_analysis_windows", return_value=[
                    (0, 300_000, 0, 302_000), (300_000, 600_000, 298_000, 602_000),
                    (600_000, 1_800_000, 598_000, 1_800_000),
                ]),
                patch("evaluate_recordings.read_active_enrollments",
                      side_effect=lambda db, scope: active_samples if scope[0] == "rounds" else {}),
                patch("evaluate_recordings.read_enrollment_gallery", side_effect=enrollment_gallery),
                patch("evaluate_recordings.score_enrollment_trial", side_effect=enrollment_trial),
            ):
                self.assertEqual(evaluate(db_path, None, None)["scope"], "evaluation")
                with self.assertIssue("missing_enrollment_source"):
                    evaluate(db_path, None, None, acceptance=True)
                run["recordings"]["rounds"]["enrollment_source_id"] = "rounds"
                with self.assertIssue("missing_calibration_report"):
                    evaluate(db_path, None, None, acceptance=True)
                calibration_path.write_text(json.dumps(dict(calibration, status="validation_failed")))
                with self.assertIssue("invalid_calibration_report"):
                    full_acceptance()
                far_false_candidate = deepcopy(calibration)
                far_false_candidate["validation"]["by_device_distance"][1]["counts"]["unknown"].update(rejected=10, false_candidate=1)
                far_false_candidate["validation"]["totals"]["unknown"].update(rejected=40, false_candidate=1)
                calibration_path.write_text(json.dumps(far_false_candidate))
                with self.assertIssue("invalid_calibration_counts"):
                    full_acceptance()
                calibration_path.write_text(json.dumps(dict(calibration, enrollment_gallery_sha256=None)))
                with self.assertIssue("missing_calibration_gallery"):
                    full_acceptance()
                calibration_path.write_text(json.dumps(dict(calibration, calibration_wav_sha256=[case_hashes["overlap"]])))
                with self.assertIssue("reused_calibration_audio", case="overlap"):
                    full_acceptance()
                calibration_path.write_text(json.dumps(dict(calibration, validation_wav_sha256=[case_hashes["overlap"]])))
                with self.assertIssue("reused_validation_audio", case="overlap"):
                    full_acceptance()
                calibration_path.write_text(json.dumps(dict(calibration, validation_wav_sha256=["6" * 64])))
                with self.assertIssue("overlapping_calibration_splits"):
                    full_acceptance()
                calibration_path.write_text(json.dumps(dict(calibration, validation_wav_sha256=[])))
                with self.assertIssue("invalid_calibration_digests", split="validation"):
                    full_acceptance()
                calibration_path.write_text(json.dumps(dict(calibration, profile=dict(calibration["profile"], candidate_threshold=0.65))))
                with self.assertIssue("active_profile_mismatch"):
                    full_acceptance()
                calibration_path.write_text(json.dumps(calibration))
                with self.assertIssue("missing_identity_group"):
                    full_acceptance()
                unknown_calibrated = True
                with self.assertIssue("insufficient_cross_day_speakers", actual=0, minimum=3):
                    full_acceptance()
                run["recordings"]["rounds"]["enrollment_trials"] = [
                    {"speaker": alias, "contact_id": contact, "segment_id": "segment-" + alias}
                    for alias, contact in contacts.items()
                ]
                with self.assertIssue("insufficient_cross_day_speakers", actual=1, minimum=3):
                    full_acceptance()
                later_calibrated.update({"b", "c"})
                active_samples.clear()
                with self.assertIssue("no_active_enrollments"):
                    full_acceptance()
                active_samples.update({**earlier_samples, "sample-b": (0, 3000)})
                with self.assertIssue("insufficient_cross_day_speakers", actual=2, minimum=3):
                    full_acceptance()
                active_samples.update(earlier_samples)
                later_probes.update(b=(0, 2500), c=(2500, 5000))
                del run["recordings"]["rounds"]["enrollment_source_id"]
                diagnostic = evaluate(db_path, None, None)
                run["recordings"]["rounds"]["enrollment_source_id"] = "rounds"
                self.assertEqual(diagnostic["cases"]["overlap"]["identity"]["known_correct"], 1)
                self.assertEqual(diagnostic["cases"]["overlap"]["identity"]["known_misidentified"], 1)
                self.assertEqual([probe["outcome"] for probe in diagnostic["cases"]["overlap"]["voice_match_probes"]],
                                 ["same", "different", "mixed"])
                with self.assertIssue("insufficient_cross_day_speakers", actual=1, minimum=3):
                    full_acceptance()
                later_probes.update(b=(3500, 6000), c=(6000, 9000))
                with self.assertIssue("missing_long_gap_pair"):
                    full_acceptance()
                split_calibrated = True
                later_probes["late"] = (620_000, 623_000)
                capture_receipt.update(gap_count=1, gap_ms=3000, longest_continuous_ms=900_000)
                with self.assertIssue("missing_continuous_capture"):
                    full_acceptance()
                capture_receipt.update(continuous_capture)
                report = full_acceptance()
                self.assertEqual(report["scope"], "acceptance")
                self.assertEqual(report["corpus_coverage"]["missing"], [])
                self.assertEqual(report["time_zone"], "Asia/Shanghai")
                self.assertEqual(report["recording_date_sources"], {"recorder": len(samples)})
                self.assertEqual(report["enrollment_cases"], ["rounds"])
                self.assertEqual(report["identity_gallery_sha256"], galleries["overlap"])
                self.assertEqual(report["identity_gallery_quality_version"], model["quality_version"])
                self.assertEqual(report["voice_calibration"], {"evaluation_id": evaluation_id,
                                                              "report_sha256": hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
                                                              "enrollment_gallery_sha256": gallery_fingerprint(),
                                                              "device_distances": [{"device": "mic", "distance_cm": 100},
                                                                                   {"device": "mic", "distance_cm": 300}],
                                                              "limits": calibration["limits"]})
                self.assertNotIn("identity", report["cases"]["rounds"])
                self.assertEqual(report["total"]["identity"]["known"], 5)
                self.assertEqual(report["total"]["identity"]["known_independent_trials"], 4)
                self.assertEqual(report["total"]["identity"]["unknown_independent_trials"], 1)
                self.assertEqual(set(report["cross_day_identity"]), {"a", "b", "c"})
                samples["new"]["device"] = "Clip"
                with self.assertIssue("uncalibrated_condition", device="Clip", distance="300 cm"):
                    full_acceptance()
                samples["new"]["device"] = "mic"
                samples["new"]["distance_cm"] = 100
                with self.assertIssue("missing_pickup_distance", device="mic", missing="300 cm"):
                    full_acceptance()
                samples["new"]["distance_cm"] = 300
                enrollment_receipt_ids["c"] = "another-enrollment"
                with self.assertIssue("insufficient_cross_day_speakers", actual=2, minimum=3):
                    full_acceptance()
                enrollment_receipt_ids["c"] = "sample-c"
                self.assertEqual(report["cases"]["overlap"]["verified_match_selections"], 4)
                self.assertEqual(report["total"]["long_gap_identity"], {"pairs": 1, "both_correct": 1, "with_misidentification": 0})
                # Only "overlap" contains the correctly identified pair. A different
                # recording's continuous capture cannot establish that result.
                with patch.dict(samples["one"], duration_ms=1_800_000):
                    microphone_cases = {"one"}
                    with self.assertIssue("no_verified_long_gap_match"):
                        full_acceptance()
                    microphone_cases = {"one", "overlap"}
                    both = full_acceptance()
                    self.assertEqual(set(both["long_session_capture"]), microphone_cases)
                    self.assertEqual(both["total"]["long_gap_identity"], report["total"]["long_gap_identity"])
                    microphone_cases = {"overlap"}
                for late_status, late_match_alias in [("review", "a"), ("unknown", "a"), ("candidate", "b")]:
                    del run["recordings"]["rounds"]["enrollment_source_id"]
                    diagnostic = evaluate(db_path, None, None)
                    run["recordings"]["rounds"]["enrollment_source_id"] = "rounds"
                    self.assertEqual(diagnostic["total"]["long_gap_identity"]["pairs"], 1)
                    self.assertEqual(diagnostic["total"]["long_gap_identity"]["both_correct"], 0)
                    with self.assertIssue("no_verified_long_gap_match"):
                        full_acceptance()
                late_status, late_match_alias = "candidate", "a"
                for unknown_status in ("candidate", "review"):
                    with self.assertIssue("overall_limits_failed"):
                        full_acceptance()
                unknown_status = "unknown"
                samples["overlap"]["distance_cm"] = 300
                single_status = "unknown"
                with self.assertIssue("condition_limits_failed", device="mic", distance="100 cm"):
                    full_acceptance()
                samples["overlap"]["distance_cm"] = 100
                single_status = "candidate"
                pair, = report["cases"]["overlap"]["long_gap_identity"]
                self.assertEqual(pair["unshared_boundary"], {"after_window": 0, "input_overlap_ms": [298_000, 302_000],
                                                             "shared_reference_speakers": []})
                self.assertEqual(report["long_session_capture"]["overlap"], {
                    "source_recording_sha256": report["cases"]["overlap"]["recording_binding_sha256"],
                    **continuous_capture,
                })
                galleries["new"] = "b" * 64
                with self.assertIssue("mixed_galleries"):
                    full_acceptance()
                galleries["new"] = gallery_fingerprint()
                galleries.update(dict.fromkeys(samples, "b" * 64))
                with self.assertIssue("calibration_gallery_mismatch"):
                    full_acceptance()
                calibration_path.write_text(json.dumps(dict(calibration, enrollment_gallery_sha256="b" * 64)))
                with self.assertIssue("enrollment_gallery_mismatch"):
                    full_acceptance()
                calibration_path.write_text(json.dumps(calibration))
                galleries.update(dict.fromkeys(samples, gallery_fingerprint()))
                for alias, evidence in report["cross_day_identity"].items():
                    enrollment_start, enrollment_end = earlier_samples["sample-" + alias]
                    probe_start, probe_end = later_probes[alias]
                    self.assertEqual(evidence, {"overlap": {
                        "enrollment_case": "rounds", "enrollment_start_ms": enrollment_start,
                        "enrollment_end_ms": enrollment_end, "probe_start_ms": probe_start, "probe_end_ms": probe_end,
                    }})
                prior = Path(directory) / "partial.json"
                prior.write_text(json.dumps(dict(report, scope="evaluation")))
                with self.assertIssue("baseline_scope_mismatch"):
                    compare_reports(prior, report)
                prior.write_text(json.dumps({key: value for key, value in report.items() if key != "voice_calibration"}))
                with self.assertIssue("missing_baseline_calibration"):
                    compare_reports(prior, report)
                prior.write_text(json.dumps(dict(report, enrollment_cases=["one"])))
                with self.assertIssue("baseline_enrollment_cases_mismatch"):
                    compare_reports(prior, report)
                other_library = deepcopy(report)
                other_library["voice_calibration"]["enrollment_gallery_sha256"] = "b" * 64
                prior.write_text(json.dumps(other_library))
                with self.assertIssue("baseline_gallery_mismatch"):
                    compare_reports(prior, report)
                prior.write_text(json.dumps({key: value for key, value in report.items() if key != "cross_day_identity"}))
                with self.assertIssue("missing_baseline_cross_day"):
                    compare_reports(prior, report)
                old_evidence = {alias: {"earliest_cases": ["rounds"], "later_profiled_cases": ["overlap"]} for alias in contacts}
                prior.write_text(json.dumps(dict(report, cross_day_identity=old_evidence)))
                with self.assertIssue("missing_baseline_cross_day"):
                    compare_reports(prior, report)
                invalid_probe = deepcopy(report)
                invalid_probe["cross_day_identity"]["a"]["overlap"]["probe_end_ms"] = samples["overlap"]["duration_ms"] + 1
                prior.write_text(json.dumps(invalid_probe))
                with self.assertIssue("missing_baseline_cross_day"):
                    compare_reports(prior, report)
                missing_trial = deepcopy(report)
                missing_trial["cases"]["rounds"]["enrollment_trials"].pop()
                prior.write_text(json.dumps(missing_trial))
                with self.assertIssue("baseline_enrollment_mismatch"):
                    compare_reports(prior, report)
                unverified_rates = deepcopy(report)
                unverified_rates["total"]["enrollment_trials"]["wrong_speaker_rate"] = 0.5
                prior.write_text(json.dumps(unverified_rates))
                with self.assertIssue("baseline_selection_mismatch"):
                    compare_reports(prior, report)
                prior_without_far_condition = deepcopy(report)
                prior_without_far_condition["voice_calibration"]["device_distances"].pop()
                prior.write_text(json.dumps(prior_without_far_condition))
                with self.assertIssue("uncalibrated_condition", device="mic", distance="300 cm"):
                    compare_reports(prior, report)
                prior_swapped_conditions = deepcopy(report)
                prior_swapped_conditions["cases"]["one"]["identity_condition"]["distance_cm"] = 300
                prior_swapped_conditions["cases"]["new"]["identity_condition"]["distance_cm"] = 100
                prior.write_text(json.dumps(prior_swapped_conditions))
                with self.assertIssue("baseline_conditions_mismatch"):
                    compare_reports(prior, report)
                prior.write_text(json.dumps({key: value for key, value in report.items() if key != "verified_audio_sources"}))
                with self.assertIssue("missing_baseline_audio"):
                    compare_reports(prior, report)
                unverified_timing = deepcopy(report)
                unverified_timing["cases"]["overlap"]["upload_time_source"] = "client_manifest"
                prior.write_text(json.dumps(unverified_timing))
                with self.assertIssue("missing_baseline_upload_time"):
                    compare_reports(prior, report)
                old_matches = deepcopy(report)
                del old_matches["cases"]["overlap"]["verified_match_selections"]
                prior.write_text(json.dumps(old_matches))
                with self.assertIssue("missing_baseline_selections"):
                    compare_reports(prior, report)
                old_people = deepcopy(report)
                del old_people["cases"]["overlap"]["identity_people"]
                prior.write_text(json.dumps(old_people))
                with self.assertIssue("invalid_identity_roster"):
                    compare_reports(prior, report)
                unverified_gap = deepcopy(report)
                pair, = unverified_gap["cases"]["overlap"]["long_gap_identity"]
                del pair["unshared_boundary"]
                prior.write_text(json.dumps(unverified_gap))
                with self.assertIssue("invalid_baseline_long_gap"):
                    compare_reports(prior, report)
                missing_windows = deepcopy(report)
                del missing_windows["cases"]["overlap"]["window_bounds_ms"]
                prior.write_text(json.dumps(missing_windows))
                with self.assertIssue("invalid_baseline_long_gap"):
                    compare_reports(prior, report)
                false_cut = deepcopy(report)
                false_cut["cases"]["overlap"]["long_gap_identity"][0]["unshared_boundary"]["input_overlap_ms"][1] += 100
                prior.write_text(json.dumps(false_cut))
                with self.assertIssue("invalid_baseline_long_gap"):
                    compare_reports(prior, report)
                shared_target = deepcopy(report)
                pair, = shared_target["cases"]["overlap"]["long_gap_identity"]
                pair["unshared_boundary"]["shared_reference_speakers"].append(pair["speaker"])
                prior.write_text(json.dumps(shared_target))
                with self.assertIssue("invalid_baseline_long_gap"):
                    compare_reports(prior, report)
                wrong_outcome = deepcopy(report)
                gap_after = wrong_outcome["cases"]["overlap"]["long_gap_identity"][0]["probes"][1]
                gap_after["identity_outcome"] = "misidentified"
                corresponding = next(row for row in wrong_outcome["cases"]["overlap"]["voice_match_probes"]
                                     if row["speaker_label"] == gap_after["speaker_label"])
                corresponding["identity_outcome"] = "misidentified"
                wrong_outcome["total"]["long_gap_identity"].update(both_correct=0, with_misidentification=1)
                prior.write_text(json.dumps(wrong_outcome))
                with self.assertIssue("invalid_baseline_long_gap"):
                    compare_reports(prior, report)
                wrong_outcome["total"]["long_gap_identity"].update(both_correct=1, with_misidentification=0)
                prior.write_text(json.dumps(wrong_outcome))
                with self.assertIssue("invalid_baseline_long_gap"):
                    compare_reports(prior, report)
                gap_after["identity_outcome"] = "correct"
                prior.write_text(json.dumps(wrong_outcome))
                with self.assertIssue("invalid_baseline_long_gap"):
                    compare_reports(prior, report)
                independent_run = deepcopy(report)
                for digit, sample in zip("abcd", independent_run["cases"].values()):
                    sample["recording_binding_sha256"] = digit * 64
                prior.write_text(json.dumps(independent_run))
                self.assertEqual(compare_reports(prior, report)["total"]["known_candidate_accuracy"]["delta"], 0)
                detached = deepcopy(both)
                del detached["long_session_capture"]["overlap"]
                detached["corpus_coverage"]["supported_cases"]["long-session"] = ["one"]
                prior.write_text(json.dumps(detached))
                for digit, sample in zip("abcd", detached["cases"].values()):
                    sample["recording_binding_sha256"] = digit * 64
                with self.assertIssue("baseline_long_gap_mismatch"):
                    compare_reports(prior, detached)
                prior.write_text(json.dumps(dict(report, long_session_capture={})))
                with self.assertIssue("baseline_capture_mismatch"):
                    compare_reports(prior, report)

                prior.write_text(json.dumps(report))
                for key, binding in run["recordings"].items():
                    binding["id"] = "fresh-" + key
                run["recordings"]["rounds"]["enrollment_source_id"] = "fresh-rounds"
                with self.assertIssue("no_active_enrollments"):
                    full_acceptance()

                # New recordings are evaluated against the same immutable
                # authorized samples, whose source still lives on the original.
                run["recordings"]["rounds"]["enrollment_source_id"] = "rounds"
                with self.assertIssue("missing_continuous_capture"):
                    full_acceptance()
                run["recordings"]["overlap"]["capture_source_id"] = "overlap"

                capture_owner = "wrong-owner"
                with self.assertIssue("capture_owner_mismatch"):
                    full_acceptance()
                capture_owner = "owner"
                capture_wav = "9" * 64
                with self.assertIssue("capture_audio_mismatch"):
                    full_acceptance()
                capture_wav = case_hashes["overlap"]
                rerun = full_acceptance()
                self.assertEqual(rerun["long_session_capture"], report["long_session_capture"])
                self.assertEqual(rerun["cross_day_identity"], report["cross_day_identity"])
                self.assertEqual(rerun["total"]["enrollment"], report["total"]["enrollment"])
                self.assertEqual(compare_reports(prior, rerun)["total"]["known_candidate_accuracy"]["delta"], 0)
                with self.assertIssue("reused_baseline_recording"):
                    compare_reports(prior, report)

                original_embeddings = embeddings.copy()
                for alias in contacts:
                    embeddings[alias] = "new-embedding-" + alias
                galleries.update(dict.fromkeys(samples, gallery_fingerprint()))
                with self.assertIssue("calibration_gallery_mismatch"):
                    full_acceptance()
                calibration_path.write_text(json.dumps(dict(calibration, enrollment_gallery_sha256=gallery_fingerprint())))
                same_model = full_acceptance()
                with self.assertIssue("baseline_embeddings_mismatch"):
                    compare_reports(prior, same_model)
                model["model_revision"] = "v2"
                new_evaluation = "cd" * 32
                profile_key = "campp-" + new_evaluation[:24]
                run["voice"]["profile"] = profile_key
                calibration_path.write_text(json.dumps(calibration | model | {
                    "evaluation_id": new_evaluation, "enrollment_gallery_sha256": gallery_fingerprint(),
                    "profile": calibration["profile"] | model | {"key": profile_key, "evaluation_id": new_evaluation},
                }))
                changed_model = full_acceptance()
                self.assertNotEqual(changed_model["identity_gallery_sha256"], report["identity_gallery_sha256"])
                self.assertEqual(changed_model["identity_gallery_sources_sha256"], report["identity_gallery_sources_sha256"])
                self.assertTrue(compare_reports(prior, changed_model)["embedding_gallery_changed"])
                active_samples["sample-a"] = (100, 2900)
                with self.assertIssue("baseline_sources_mismatch"):
                    compare_reports(prior, full_acceptance())
                active_samples.update(earlier_samples)
                embeddings.update(original_embeddings)
                model["model_revision"] = "v1"
                profile_key = calibration["profile"]["key"]
                run["voice"]["profile"] = profile_key
                calibration_path.write_text(json.dumps(calibration))
                galleries.update(dict.fromkeys(samples, gallery_fingerprint()))

                source_owner = "another-account"
                with self.assertIssue("enrollment_owner_mismatch"):
                    full_acceptance()
                source_owner = "owner"
                source_wav_sha256 = "e" * 64
                with self.assertIssue("enrollment_audio_mismatch"):
                    full_acceptance()
                source_wav_sha256 = case_hashes["rounds"]
                active_samples.clear()
                with self.assertIssue("no_active_enrollments"):
                    full_acceptance()

    def test_public_diagnostic_uses_provenance_without_claiming_recording_consent(self):
        sample = {
            "id": "public-sample", "source_sha256": "a" * 64, "duration_ms": 500, "recorded_on": None,
            "scenarios": ["overlap"], "environment": "meeting", "device": "array", "distance_cm": None,
            "participants": ["a"], "segments": [segment(50, 100, "a", "甲")],
        }
        source = {"name": "public corpus", "revision": "public-release-1", "url": "https://example.org/corpus"}
        binding = {"id": "rec_" + "a" * 32}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus, run = root / "corpus.json", root / "run.json"
            corpus.write_text(json.dumps({"version": 1, "source": source, "cases": [sample]}))
            run.write_text(json.dumps({"version": 1, "recordings": {"public-sample": binding}}))
            with self.assertIssue("invalid_manifest"):
                load_inputs(corpus, run)
            self.assertEqual(load_inputs(corpus, run, diagnostic=True)[3], source)
            binding["enrollment_trials"] = [{"speaker": "a", "segment_id": "rec_" + "1" * 32, "contact_id": "rec_" + "2" * 32}]
            run.write_text(json.dumps({"version": 1, "recordings": {"public-sample": binding}}))
            self.assertEqual(load_inputs(corpus, run, diagnostic=True)[1]["recordings"]["public-sample"], binding)
            with self.assertIssue("diagnostic_audio_required"):
                evaluate(None, corpus, run, diagnostic=True)
            with self.assertIssue("diagnostic_acceptance"):
                evaluate(None, corpus, run, diagnostic=True, acceptance=True, verify_audio=True)
            binding["enrollment_trials"][0]["speaker"] = "outside-reference"
            run.write_text(json.dumps({"version": 1, "recordings": {"public-sample": binding}}))
            with self.assertIssue("invalid_enrollment_trial"):
                load_inputs(corpus, run, diagnostic=True)
