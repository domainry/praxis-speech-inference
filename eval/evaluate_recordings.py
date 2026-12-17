"""Score a fixed, annotated audio corpus against completed local Recorder runs."""

import argparse
import hashlib
import json
import os
import re
import stat
import unicodedata
import wave
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from itertools import accumulate
from math import isfinite
from pathlib import Path

from scipy.optimize import linear_sum_assignment

from capture_dates import check_recording_date, parse_time_zone, recording_day
from evaluation_errors import EvaluationError, Issue
from recorder_evidence import CURRENT_VOICE_MATCH_RECEIPT, LOCAL_DSN_FILE, audio_root as configured_audio_root, read_snapshot
from speaker_tracks import matched_speaker_times, maximum_overlap_mapping
from voice_match import (CROSS_DAY_CONTACTS_REQUIRED, PRODUCT_PICKUP_DISTANCES_CM, VOICE_QUALITY_REJECTIONS,
                         passes_score_limits, valid_calibration_score_evidence, valid_score_limits)
from voiceprint import MIN_VOICED_MS


REPORT_VERSION = 18
CALIBRATION_REPORT_VERSION = 5
CALIBRATION_VECTOR_SOURCE = "runtime_stored_embedding"
CALIBRATION_PROBE_SOURCE = "runtime_selected_receipts"
PCM_RATE = 16000
LONG_SESSION_MIN_MS = 30 * 60_000
LONG_SESSION_MAX_MS = 60 * 60_000
AUDIO_RECEIPT_FIELDS = (
    "storage_key", "original_format", "source_bytes", "source_sha256", "wav_bytes", "wav_sha256", "duration_ms",
)
IDENTIFIER = re.compile(r"[a-zA-Z0-9_-]{1,120}")
RECORD_ID = re.compile(r"rec_[a-f0-9]{32}")
REFERENCE_ID = re.compile(r"[a-zA-Z0-9_-]{1,160}")
SHA256 = re.compile(r"[a-f0-9]{64}")
CASE_FIELDS = {
    "id", "source_sha256", "duration_ms", "recorded_on", "scenarios",
    "environment", "device", "distance_cm", "participants", "segments",
}
RECORDING_METADATA_FIELDS = {"source_sha256", "duration_ms", "recorded_on"}
VERSIONS = (
    "model_id", "model_revision", "vad_model_id", "vad_model_revision",
    "punctuation_model_id", "punctuation_model_revision", "speaker_model_id",
    "speaker_model_revision", "speaker_clustering", "batch_seconds",
)
VOICE_PROFILE_PARAMETERS = (
    "speaker_model_id", "speaker_model_revision", "review_threshold", "candidate_threshold", "match_margin",
)
VOICE_PROBE_OUTCOMES = (
    "same", "different", "mixed", "multiple_speakers", "insufficient_reference", "speaker_not_mapped", "missing_evidence",
)
VOICE_IDENTITY_OUTCOMES = ("correct", "misidentified", "rejected", "review")
ENROLLMENT_FAILURE_STATUSES = ("not_scheduled", "job_failed", "cancelled", "failed", "rejected", "inactive")
TIME_METRICS = (
    "inference_ms", "save_to_result_ms", "upload_to_result_ms", "result_to_voice_match_ms",
    "save_to_voice_match_ms", "upload_to_voice_match_ms",
)
ACCEPTANCE_SCENARIOS = {
    "single": "single speaker",
    "three-turns": "three speakers taking turns",
    "three-overlap": "three speakers with overlapping speech",
    "cross-day": "same speaker on different days",
    "new-person": "unenrolled speaker",
    "office-noise": "office noise",
    "long-session": "30-60 minute session",
    "distance-endpoints": "measured distances of 1 m and 3 m",
}


@dataclass(frozen=True)
class CalibrationEvidence:
    evaluation_id: str
    report_sha256: str
    parameters: tuple[str, str, float, float, float]
    quality_version: str
    enrollment_gallery_sha256: str
    calibration_wavs: frozenset[str]
    validation_wavs: frozenset[str]
    device_distances: frozenset[tuple[str, int]]
    limits: dict


def require(condition, issue, **context):
    if condition:
        return
    if isinstance(issue, Issue):
        raise EvaluationError(issue, **context)
    # Standalone diagnostic scripts also import this helper for their own checks.
    raise ValueError(issue)


def require_scenarios(missing):
    require(not missing, Issue.MISSING_SCENARIOS, scenarios=", ".join(ACCEPTANCE_SCENARIOS[key] for key in missing))


def identifier(value):
    return isinstance(value, str) and IDENTIFIER.fullmatch(value) is not None


def record_id(value):
    return isinstance(value, str) and RECORD_ID.fullmatch(value) is not None


def valid_sha256(digest):
    return isinstance(digest, str) and SHA256.fullmatch(digest) is not None


def interval(start, end, duration):
    return type(start) is int and type(end) is int and 0 <= start < end <= duration


def read_object(path, required, optional=frozenset()):
    data = json.loads(path.read_bytes())
    require(isinstance(data, dict) and required <= data.keys() <= required | optional
            and type(data["version"]) is int and data["version"] == 1, Issue.INVALID_MANIFEST)
    return data


def load_annotated_corpus(corpus_path, diagnostic=False):
    required = {"version", "cases", "source"} if diagnostic else {"version", "cases"}
    corpus = read_object(corpus_path, required, set() if diagnostic else {"time_zone"})
    cases, source, time_zone = validate_annotated_corpus(corpus, diagnostic)
    digest = hashlib.sha256(json.dumps(corpus, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return cases, digest, source, time_zone


def validate_annotated_corpus(corpus, diagnostic=False):
    time_zone = None if diagnostic else parse_time_zone(corpus.get("time_zone", "UTC"))
    source = corpus.get("source")
    if diagnostic:
        require(isinstance(source, dict) and source.keys() == {"name", "revision", "url"}
                and all(isinstance(value, str) and value.strip() for value in source.values())
                and source["url"].startswith("https://"), Issue.MISSING_CORPUS_SOURCE)
    require(isinstance(corpus["cases"], list) and corpus["cases"], Issue.EMPTY_CORPUS)
    cases, source_hashes = {}, set()
    for number, sample in enumerate(corpus["cases"], 1):
        require(isinstance(sample, dict) and sample.keys() == CASE_FIELDS and identifier(sample["id"]),
                Issue.INVALID_CASE, case=number)
        key, duration, source_hash = sample["id"], sample["duration_ms"], sample["source_sha256"]
        require(key not in cases and valid_sha256(source_hash)
                and source_hash not in source_hashes, Issue.DUPLICATE_OR_INVALID_CASE, case=number)
        distance = sample["distance_cm"]
        require(type(duration) is int and duration > 0 and (type(distance) is int and distance > 0 or diagnostic and distance is None),
                Issue.INVALID_DURATION_OR_DISTANCE, case=number)
        require(all(isinstance(sample[field], str) and sample[field].strip() for field in ("environment", "device")),
                Issue.MISSING_ENVIRONMENT, case=number)
        recorded_on = sample["recorded_on"]
        if recorded_on is not None or not diagnostic:
            try:
                date.fromisoformat(recorded_on)
            except (TypeError, ValueError):
                raise EvaluationError(Issue.INVALID_RECORDING_DATE, case=number) from None
        tags, participants, segments = sample["scenarios"], sample["participants"], sample["segments"]
        require(isinstance(tags, list) and tags and all(identifier(tag) for tag in tags) and len(set(tags)) == len(tags),
                Issue.INVALID_SCENARIOS, case=number)
        if diagnostic:
            require(isinstance(participants, list) and all(identifier(alias) for alias in participants)
                    and len(set(participants)) == len(participants), Issue.INVALID_PUBLIC_SPEAKERS, case=number)
        else:
            require(isinstance(participants, dict) and all(identifier(alias) and identifier(consent) for alias, consent in participants.items()),
                    Issue.INVALID_PARTICIPANTS, case=number)
        require(isinstance(segments, list), Issue.INVALID_ANNOTATIONS, case=number)
        annotated_intervals = set()
        for segment in segments:
            require(isinstance(segment, dict) and segment.keys() == {"start_ms", "end_ms", "text", "speaker"}
                    and interval(segment["start_ms"], segment["end_ms"], duration) and isinstance(segment["text"], str)
                    and identifier(segment["speaker"]) and segment["speaker"] in participants,
                    Issue.INVALID_SEGMENT, case=number)
            span = (segment["speaker"], segment["start_ms"], segment["end_ms"])
            require(span not in annotated_intervals, Issue.DUPLICATE_SEGMENT, case=number)
            annotated_intervals.add(span)
        cases[key] = sample
        source_hashes.add(source_hash)
    return cases, source, time_zone


def load_inputs(corpus_path, run_path, diagnostic=False):
    cases, digest, source, time_zone = load_annotated_corpus(corpus_path, diagnostic)
    run = load_run_bindings(run_path, cases, diagnostic)
    validate_run_references(run, cases, diagnostic)
    return cases, run, digest, source, time_zone


def load_run_bindings(run_path, case_ids, diagnostic=False):
    run = read_object(run_path, {"version", "recordings"}, set() if diagnostic else {"voice"})
    bindings = run["recordings"]
    require(isinstance(bindings, dict) and bindings.keys() == set(case_ids), Issue.INCOMPLETE_RUN)
    recording_fields = {"id", "upload_started_at_ms", "enrollment_trials"}
    if not diagnostic:
        recording_fields.update({"enrollment_source_id", "capture_source_id"})
    for binding in bindings.values():
        require(isinstance(binding, dict) and {"id"} <= binding.keys() <= recording_fields
                and record_id(binding["id"])
                and ("upload_started_at_ms" not in binding or
                     type(binding["upload_started_at_ms"]) is int and binding["upload_started_at_ms"] > 0),
                Issue.INVALID_RECORDING_BINDING)
        require("enrollment_source_id" not in binding or record_id(binding["enrollment_source_id"]),
                Issue.INVALID_ENROLLMENT_SOURCE)
        require("capture_source_id" not in binding or record_id(binding["capture_source_id"]), Issue.INVALID_CAPTURE_SOURCE)
    require(len({binding["id"] for binding in bindings.values()}) == len(bindings), Issue.REUSED_RECORDING)
    return run


def validate_run_references(run, cases, diagnostic=False):
    for key, binding in run["recordings"].items():
        trials = binding.get("enrollment_trials", [])
        aliases = {segment["speaker"] for segment in cases[key]["segments"]}
        require(isinstance(trials, list) and all(isinstance(trial, dict) and trial.keys() == {"speaker", "contact_id", "segment_id"}
                and identifier(trial["speaker"]) and trial["speaker"] in aliases
                and record_id(trial["contact_id"]) and record_id(trial["segment_id"]) for trial in trials)
                and len({(trial["contact_id"], trial["segment_id"]) for trial in trials}) == len(trials),
                Issue.INVALID_ENROLLMENT_TRIAL)
    if "voice" in run:
        voice = run["voice"]
        known_aliases = {alias for case in cases.values() for alias in case["participants"]}
        require(isinstance(voice, dict) and voice.keys() == {"profile", "contacts"} and identifier(voice["profile"])
                and isinstance(voice["contacts"], dict) and voice["contacts"] and voice["contacts"].keys() <= known_aliases
                and all(identifier(contact) for contact in voice["contacts"].values())
                and len(set(voice["contacts"].values())) == len(voice["contacts"]),
                Issue.INVALID_VOICE_PROFILE)


def normalize_text(segments):
    ordered = sorted(segments, key=lambda item: (item["start_ms"], item["end_ms"]))
    text = unicodedata.normalize("NFKC", "".join(item["text"] for item in ordered)).casefold()
    return "".join(char for char in text if not char.isspace() and not unicodedata.category(char).startswith("P"))


def edit_distance(reference, hypothesis):
    # Bit-parallel Levenshtein keeps a whole DP column in two bit vectors, so
    # long transcripts do not allocate a character-by-character matrix.
    if len(reference) > len(hypothesis):
        reference, hypothesis = hypothesis, reference
    if not reference:
        return len(hypothesis)
    mask = defaultdict(int)
    for i, char in enumerate(reference):
        mask[char] |= 1 << i
    positive, negative = ~0, 0
    score, last = len(reference), 1 << (len(reference) - 1)
    for char in hypothesis:
        equal = mask.get(char, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        plus = negative | ~(horizontal | positive)
        minus = positive & horizontal
        score += bool(plus & last) - bool(minus & last)
        plus, minus = (plus << 1) | 1, minus << 1
        positive, negative = minus | ~(vertical | plus), plus & vertical
    return score


def speaker_text_streams(segments):
    streams = defaultdict(list)
    for segment in segments:
        streams[segment["speaker"]].append(segment)
    return [normalize_text(stream) for stream in streams.values()]


def speaker_text_errors(reference, hypothesis):
    expected, actual = speaker_text_streams(reference), speaker_text_streams(hypothesis)
    reference_chars = sum(map(len, expected))
    streams = max(len(expected), len(actual))
    if streams == 0:
        return 0, 0
    expected.extend([""] * (streams - len(expected)))
    actual.extend([""] * (streams - len(actual)))
    costs = [[edit_distance(left, right) for right in actual] for left in expected]
    rows, columns = linear_sum_assignment(costs)
    return reference_chars, sum(costs[row][column] for row, column in zip(rows, columns))


def diarization(reference, hypothesis):
    events = defaultdict(list)
    for stream, segments in enumerate((reference, hypothesis)):
        for segment in segments:
            speaker = segment["speaker"]
            events[segment["start_ms"]].append((stream, speaker, 1))
            events[segment["end_ms"]].append((stream, speaker, -1))
    active = (Counter(), Counter())
    overlaps = Counter()
    total, missed, false_alarm, paired, cursor = 0, 0, 0, 0, 0
    overlap_reference, overlap_predicted, overlap_detected = 0, 0, 0
    reference_overlap_ranges = []
    for timestamp, changes in sorted(events.items()):
        width = timestamp - cursor
        expected, actual = map(len, active)
        total += expected * width
        missed += max(expected - actual, 0) * width
        false_alarm += max(actual - expected, 0) * width
        paired += min(expected, actual) * width
        if expected >= 2:
            overlap_reference += width
            reference_overlap_ranges.append((cursor, timestamp))
        if actual >= 2:
            overlap_predicted += width
            if expected >= 2:
                overlap_detected += width
        for known in active[0]:
            for predicted in active[1]:
                if predicted is not None:
                    overlaps[known, predicted] += width
        for stream, speaker, increment in changes:
            active[stream][speaker] += increment
            if active[stream][speaker] == 0:
                del active[stream][speaker]
        cursor = timestamp

    mapping, matched = maximum_overlap_mapping(overlaps)
    return {
        "reference_speaker_ms": total, "missed_ms": missed,
        "false_alarm_ms": false_alarm, "confusion_ms": paired - matched,
        "overlap_reference_ms": overlap_reference, "overlap_predicted_ms": overlap_predicted,
        "overlap_detected_ms": overlap_detected,
    }, mapping, reference_overlap_ranges


def corpus_coverage(cases, voice, *, diagnostic=False):
    covered = {scenario: set() for scenario in ACCEPTANCE_SCENARIOS}
    dates_by_speaker = defaultdict(lambda: defaultdict(set))
    distance_cases = {distance: set() for distance in PRODUCT_PICKUP_DISTANCES_CM}
    registered = voice["contacts"].keys() if voice else None
    for key, sample in cases.items():
        reference = sample["segments"]
        if not normalize_text(reference):
            continue
        speakers = {segment["speaker"] for segment in reference}
        if len(speakers) == 1:
            covered["single"].add(key)
        if len(speakers) == 3:
            timing, _, _ = diarization(reference, [])
            scenario = "three-overlap" if timing["overlap_reference_ms"] else "three-turns"
            covered[scenario].add(key)
        recorded_on = sample.get("recorded_on")
        # Public reference labels can restart at speaker-1 in each recording.
        if recorded_on and not diagnostic:
            day = date.fromisoformat(recorded_on)
            recurring_speakers = speakers if registered is None else speakers & registered
            for speaker in recurring_speakers:
                dates_by_speaker[speaker][day].add(key)
        if registered is not None and speakers - registered:
            covered["new-person"].add(key)
        if "office-noise" in sample["scenarios"]:
            covered["office-noise"].add(key)
        if LONG_SESSION_MIN_MS <= sample["duration_ms"] <= LONG_SESSION_MAX_MS:
            covered["long-session"].add(key)
        distance = sample["distance_cm"]
        if distance in distance_cases:
            distance_cases[distance].add(key)

    for dates in dates_by_speaker.values():
        if len(dates) >= 2:
            for recordings in dates.values():
                covered["cross-day"].update(recordings)
    if all(distance_cases.values()):
        covered["distance-endpoints"].update(*distance_cases.values())
    return {
        "supported_cases": {scenario: sorted(matches) for scenario, matches in covered.items()},
        "missing": [scenario for scenario, matches in covered.items() if not matches],
        "distance_samples_cm": {str(distance): sorted(matches) for distance, matches in distance_cases.items()},
    }


def cross_day_identity_evidence(cases, match_sources, active_enrollment_sources):
    dates = {key: date.fromisoformat(sample["recorded_on"]) for key, sample in cases.items()}
    evidence = defaultdict(dict)
    for later_case, sources in sorted(match_sources.items()):
        for alias, enrollment, probe in sources:
            if later_case in evidence.get(alias, {}) or enrollment not in active_enrollment_sources:
                continue
            source_case, start, end = active_enrollment_sources[enrollment]
            if dates[source_case] >= dates[later_case]:
                continue
            source_reference = cases[source_case]["segments"]
            if reference_voice(source_reference, start, end, alias, MIN_VOICED_MS)["outcome"] == "same":
                evidence[alias][later_case] = {
                    "enrollment_case": source_case, "enrollment_start_ms": start, "enrollment_end_ms": end,
                    "probe_start_ms": probe["start_ms"], "probe_end_ms": probe["end_ms"],
                }
    return dict(sorted(evidence.items()))


@contextmanager
def regular_audio_file(path):
    def open_file(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    with open(path, "rb", opener=open_file) as stream:
        require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), Issue.NOT_REGULAR_FILE)
        yield stream


def require_file_digest(stream, size, digest, issue, *, case):
    require(type(size) is int and size > 0 and os.fstat(stream.fileno()).st_size == size
            and hashlib.file_digest(stream, "sha256").hexdigest() == digest, issue, case=case)


def audio_evidence(root, info, name):
    key, source = info["storage_key"], info["source"]
    require(source in ("microphone", "file") and valid_sha256(key)
            and info["asset_duration_ms"] == info["duration_ms"], Issue.INVALID_AUDIO_METADATA, case=name)
    owner = hashlib.sha256("\0".join(("recorder-owner-v1", info["tenant_id"], info["owner_user_id"])).encode()).hexdigest()
    folder = root / owner / key
    require(not folder.parent.is_symlink() and not folder.is_symlink()
            and not (folder.parent / ".deleted" / key).exists(), Issue.UNSAFE_AUDIO_DIRECTORY, case=name)
    try:
        with regular_audio_file(folder / "normalized.wav") as stream:
            require_file_digest(stream, info["wav_bytes"], info["wav_sha256"], Issue.WAV_DIGEST_MISMATCH, case=name)
            stream.seek(0)
            with wave.open(stream, "rb") as audio:
                require((audio.getframerate(), audio.getnchannels(), audio.getsampwidth(), audio.getcomptype())
                        == (PCM_RATE, 1, 2, "NONE"), Issue.INVALID_WAV_FORMAT, case=name)
                frames = audio.getnframes()
        require(frames > 0 and abs(frames * 1000 - info["duration_ms"] * PCM_RATE) < PCM_RATE,
                Issue.WAV_DURATION_MISMATCH, case=name)
        if source == "file":
            with regular_audio_file(folder / "original") as stream:
                require_file_digest(stream, info["source_bytes"], info["source_sha256"],
                                    Issue.ORIGINAL_DIGEST_MISMATCH, case=name)
        else:
            require(info["source_sha256"] == info["wav_sha256"] and info["source_bytes"] == info["wav_bytes"],
                    Issue.CAPTURE_DIGEST_MISMATCH, case=name)
        receipt_name = "file-upload.json" if source == "file" else "capture.json"
        with regular_audio_file(folder / receipt_name) as stream:
            raw = stream.read((2 << 20) + 1)
        require(len(raw) <= (2 << 20), Issue.RECEIPT_TOO_LARGE, case=name)
        receipt = json.loads(raw)
    except (OSError, EOFError, wave.Error, UnicodeError, json.JSONDecodeError):
        raise EvaluationError(Issue.AUDIO_READ_FAILED, case=name) from None
    expected = {key: info[key] for key in AUDIO_RECEIPT_FIELDS}
    require(isinstance(receipt, dict) and receipt.get("audio") == expected,
            Issue.RECEIPT_MISMATCH, case=name)
    result = {"source": source, "wav_frames": frames, "wav_bytes": info["wav_bytes"], "source_bytes": info["source_bytes"]}
    if "first_chunk_received_at" in receipt:
        started = receipt["first_chunk_received_at"]
        require(type(started) is int and 0 < started <= info["saved_at"], Issue.INVALID_FIRST_CHUNK_TIME, case=name)
        result["first_chunk_received_at"] = started
    complete = receipt.get("complete")
    require(isinstance(complete, dict), Issue.MISSING_COMPLETION_RECEIPT, case=name)
    if source == "file":
        require(complete.get("file_bytes") == info["source_bytes"], Issue.UPLOAD_SIZE_MISMATCH, case=name)
    else:
        timeline = complete.get("timeline")
        require(complete.get("samples") == frames and complete.get("recorded_at", 0) == (info["recorded_at"] or 0)
                and isinstance(timeline, dict), Issue.INVALID_CAPTURE_TIMELINE, case=name)
        gaps = timeline.get("gaps")
        require(gaps is None or isinstance(gaps, list) and len(gaps) <= 4096, Issue.INVALID_CAPTURE_GAP, case=name)
        cuts = [0]
        gap_ms = 0
        for gap in gaps or ():
            require(isinstance(gap, dict) and type(gap.get("after_samples")) is int
                    and cuts[-1] <= gap["after_samples"] <= frames
                    and type(gap.get("duration_ms")) is int and 1 <= gap["duration_ms"] <= 365 * 24 * 60 * 60 * 1000
                    and gap.get("kind") in ("pause", "interruption"), Issue.INVALID_CAPTURE_GAP, case=name)
            cuts.append(gap["after_samples"])
            gap_ms += gap["duration_ms"]
        cuts.append(frames)
        result["capture_timeline"] = {
            "gap_count": len(cuts) - 2, "gap_ms": gap_ms,
            "longest_continuous_ms": max(right - left for left, right in zip(cuts, cuts[1:])) * 1000 // PCM_RATE,
        }
    return result


def read_recording_info(db, recording_id):
    return db.execute("""
        SELECT r.tenant_id, r.owner_user_id, r.source, r.status, r.failure_code, r.attempts, r.saved_at, r.recorded_at,
               r.duration_ms, a.source_sha256, a.source_bytes, a.original_format, a.storage_key, a.wav_bytes,
               a.wav_sha256, a.duration_ms AS asset_duration_ms, max(o.finished_at) AS finished_at
        FROM recording r
        JOIN audio_asset a ON a.audio_asset_id = r.audio AND a.deleted = FALSE
             AND a.tenant_id = r.tenant_id AND a.owner_user_id = r.owner_user_id
        LEFT JOIN _operations o ON o.resource_id = r.recording_id AND o.tenant_id = r.tenant_id
             AND o.action_key = 'recording.analyze' AND o.status = 'succeeded'
             AND (NULLIF(o.result_json, '')::jsonb #>> '{output,status}') = r.status AND o.finished_at >= r.analysis_updated_at
        WHERE r.recording_id = %s AND r.deleted = FALSE
        GROUP BY r.id, a.id
    """, (recording_id,)).fetchone()


def prepare_corpus(dsn_file, draft_path, run_path):
    draft = read_object(draft_path, {"version", "cases"}, {"time_zone"})
    time_zone = parse_time_zone(draft.get("time_zone", "UTC"))
    require(isinstance(draft["cases"], list) and draft["cases"], Issue.EMPTY_CORPUS)
    case_ids = set()
    for number, sample in enumerate(draft["cases"], 1):
        require(isinstance(sample, dict) and CASE_FIELDS - RECORDING_METADATA_FIELDS <= sample.keys() <= CASE_FIELDS
                and identifier(sample["id"]) and sample["id"] not in case_ids, Issue.INVALID_CASE, case=number)
        case_ids.add(sample["id"])
    run = load_run_bindings(run_path, case_ids)
    audio_root = configured_audio_root()
    prepared, digests = [], {}
    with read_snapshot(dsn_file) as db:
        owner = None
        for sample in draft["cases"]:
            name = sample["id"]
            binding = run["recordings"][name]
            info = read_recording_info(db, binding["id"])
            require(info and info["status"] in ("queued", "running", "succeeded", "failed"),
                    Issue.MISSING_RECORDING, case=name)
            account = info["tenant_id"], info["owner_user_id"]
            require(owner is None or owner == account, Issue.MIXED_OWNERS)
            owner = account
            require(valid_sha256(info["source_sha256"]) and valid_sha256(info["wav_sha256"])
                    and type(info["duration_ms"]) is int and info["duration_ms"] > 0,
                    Issue.INVALID_AUDIO_DIGEST, case=name)
            require(all(sample.get(key, info[key]) == info[key] for key in ("source_sha256", "duration_ms")),
                    Issue.MANIFEST_AUDIO_MISMATCH, case=name)
            require_distinct_recording_audio(digests, name, info["wav_sha256"])
            day = sample.get("recorded_on")
            if day is None:
                day = recording_day(info["recorded_at"], time_zone, name)
                require(day is not None, Issue.MISSING_RECORDING_DATE, case=name)
            else:
                try:
                    day = date.fromisoformat(day)
                except (TypeError, ValueError):
                    raise EvaluationError(Issue.INVALID_RECORDING_DATE, case=name) from None
                check_recording_date(day, info["recorded_at"], time_zone, name)
            upload_start = binding.get("upload_started_at_ms")
            require(upload_start is None or upload_start <= info["saved_at"], Issue.LATE_UPLOAD_START, case=name)
            audio_evidence(audio_root, info, name)
            prepared.append({**sample, "source_sha256": info["source_sha256"], "duration_ms": info["duration_ms"], "recorded_on": day.isoformat()})
    corpus = {**draft, "cases": prepared}
    cases, _, _ = validate_annotated_corpus(corpus)
    validate_run_references(run, cases)
    return corpus


def read_recording(db, binding, sample, measure_voice_timing=True, *, time_zone=None, audio_root=None, require_upload_receipt=False):
    key = binding["id"]
    name = sample["id"]
    info = read_recording_info(db, key)
    require(info and info["status"] in {"succeeded", "failed"}, Issue.INCOMPLETE_ANALYSIS, case=name)
    require(info["source_sha256"] == sample["source_sha256"] and info["duration_ms"] == sample["duration_ms"],
            Issue.RECORDING_MISMATCH, case=name)
    require(valid_sha256(info["wav_sha256"]), Issue.MISSING_WAV_DIGEST, case=name)
    finished = info["finished_at"]
    require(type(finished) is int and type(info["saved_at"]) is int and finished >= info["saved_at"] > 0,
            Issue.MISSING_ANALYSIS_RECEIPT, case=name)
    audio = audio_evidence(audio_root, info, name) if audio_root is not None else None
    if require_upload_receipt:
        upload_start = audio.get("first_chunk_received_at") if audio else None
        require(upload_start is not None, Issue.MISSING_FIRST_CHUNK, case=name)
    else:
        upload_start = binding.get("upload_started_at_ms")
        require(upload_start is None or upload_start <= info["saved_at"], Issue.LATE_UPLOAD_START, case=name)
    scope = key, info["tenant_id"], info["owner_user_id"]
    # Background records are owned by the Runtime worker. The recording is
    # the owner boundary, while its child results are joined by recording and tenant.
    transcripts = db.execute("""
        SELECT * FROM transcript WHERE recording = %s AND tenant_id = %s AND deleted = FALSE
    """, scope[:2]).fetchall()
    require(len(transcripts) == int(info["status"] == "succeeded"), Issue.TRANSCRIPT_STATUS_MISMATCH, case=name)
    model = transcripts[0] if transcripts else None
    segments = []
    if model:
        segments = db.execute("""
            SELECT start_ms, end_ms, model_text AS text, nullif(model_speaker_label, '') AS speaker
            FROM transcript_segment
            WHERE recording = %s AND tenant_id = %s AND transcript = %s
                AND deleted = FALSE AND COALESCE(derived, FALSE) = FALSE
            ORDER BY start_ms, end_ms, id
        """, (*scope[:2], model["transcript_id"])).fetchall()
        require(all(interval(row["start_ms"], row["end_ms"], info["duration_ms"]) and isinstance(row["text"], str)
                    for row in segments), Issue.INVALID_MODEL_TRANSCRIPT, case=name)
    status = {
        "status": info["status"], "failure_code": info["failure_code"], "attempts": info["attempts"],
        "normalized_wav_sha256": info["wav_sha256"],
        "model": {field: model[field] for field in VERSIONS} if model else None,
        "time": {"audio_ms": info["duration_ms"], "inference_ms": model["inference_ms"] if model else None,
                 "save_to_result_ms": finished - info["saved_at"],
                 "upload_to_result_ms": finished - upload_start if upload_start is not None else None},
    }
    if time_zone is not None:
        recorded_at = check_recording_date(date.fromisoformat(sample["recorded_on"]), info["recorded_at"], time_zone, name)
        status["recorded_on_source"] = "recorder" if recorded_at is not None else "manifest"
    if audio is not None:
        status["audio_evidence"] = audio
    if upload_start is not None:
        status["upload_time_source"] = "recorder_first_chunk" if require_upload_receipt else "client_manifest"
    matches = []
    if model and measure_voice_timing:
        matches = read_voice_match_evidence(db, scope, info["attempts"], finished)
        jobs, voice_finished = voice_match_completion(matches)
        status["voice_match_jobs"] = jobs
        if voice_finished is not None:
            status["time"].update(
                result_to_voice_match_ms=voice_finished - finished,
                save_to_voice_match_ms=voice_finished - info["saved_at"],
                upload_to_voice_match_ms=voice_finished - upload_start if upload_start is not None else None,
            )
    return scope, status, segments, matches


def recording_binding_sha256(scope):
    return hashlib.sha256("\0".join(("recorder-evaluation-recording-v1", *scope)).encode()).hexdigest()


def long_session_capture_evidence(db, source_id, scope, row, case, *, audio_root, time_zone):
    source_scope = scope
    audio = row["audio_evidence"]
    recorded_on_source = row["recorded_on_source"]
    if source_id and source_id != scope[0]:
        info = read_recording_info(db, source_id)
        require(info and info["source"] == "microphone" and info["status"] in ("queued", "running", "succeeded", "failed"),
                Issue.MISSING_MICROPHONE_SOURCE, case=case["id"])
        require((info["tenant_id"], info["owner_user_id"]) == scope[1:], Issue.CAPTURE_OWNER_MISMATCH)
        require(info["source_sha256"] == case["source_sha256"] and info["wav_sha256"] == row["normalized_wav_sha256"]
                and info["duration_ms"] == case["duration_ms"], Issue.CAPTURE_AUDIO_MISMATCH, case=case["id"])
        require(check_recording_date(date.fromisoformat(case["recorded_on"]), info["recorded_at"], time_zone, case["id"]) is not None,
                Issue.MISSING_CAPTURE_DATE, case=case["id"])
        recorded_on_source = "recorder"
        audio = audio_evidence(audio_root, info, case["id"])
        source_scope = source_id, *scope[1:]
    timeline = audio.get("capture_timeline")
    if audio["source"] != "microphone" or recorded_on_source != "recorder" or not timeline:
        return None
    if not LONG_SESSION_MIN_MS <= timeline["longest_continuous_ms"] <= case["duration_ms"]:
        return None
    return {"source_recording_sha256": recording_binding_sha256(source_scope), **timeline}


def require_distinct_recording_audio(digests, case, digest):
    if digest in digests:
        raise EvaluationError(Issue.DUPLICATE_WAV, case=case, other=digests[digest])
    digests[digest] = case


def read_analysis_windows(db, scope, duration):
    rows = db.execute("""
        SELECT DISTINCT (NULLIF(o.result_json, '')::jsonb #>> '{output,window_bounds_ms}') AS bounds
        FROM recording r
        JOIN analysis_job j ON j.tenant_id = r.tenant_id AND j.recording = r.recording_id
             AND j.attempts = r.attempts AND j.status = 'succeeded' AND j.deleted = FALSE
        JOIN record_timer t ON t.tenant_id = r.tenant_id AND t.record_id = r.recording_id AND t.deleted = FALSE
             AND t.object_key = 'recording' AND t.target_key = 'recording.analyze'
             AND (t.payload_json::jsonb ->> 'job_id') = j.analysis_job_id
             AND jsonb_typeof(t.payload_json::jsonb -> 'attempt') = 'number'
             AND (t.payload_json::jsonb ->> 'attempt') = j.attempts::text
        JOIN _operations o ON o.tenant_id = t.tenant_id AND o.reference = t.record_timer_id
             AND o.resource_id = r.recording_id AND o.action_key = t.target_key
             AND o.owner = 'action' AND o.kind = 'action.execution' AND o.status = 'succeeded'
             AND o.finished_at >= r.analysis_updated_at
        WHERE r.recording_id = %s AND r.tenant_id = %s AND r.owner_user_id = %s AND r.deleted = FALSE
          AND r.status = 'succeeded' AND (NULLIF(o.result_json, '')::jsonb #>> '{output,status}') = 'succeeded'
          AND (NULLIF(o.result_json, '')::jsonb #>> '{output,window_bounds_ms}') IS NOT NULL
    """, scope).fetchall()
    if not rows:
        return []
    require(len(rows) == 1, Issue.CONFLICTING_WINDOWS)
    return parse_analysis_windows(json.loads(rows[0]["bounds"]), duration)


def parse_analysis_windows(bounds, duration):
    issue = Issue.INVALID_WINDOWS
    require(isinstance(bounds, list) and bounds and len(bounds) % 4 == 0 and all(type(value) is int for value in bounds),
            issue)
    windows = [tuple(bounds[offset:offset + 4]) for offset in range(0, len(bounds), 4)]
    last_end = last_input_start = last_input_end = 0
    for start, end, input_start, input_end in windows:
        require(start == last_end and last_input_start <= input_start <= start < end <= duration
                and max(end, last_input_end) <= input_end <= duration + 1, issue)
        last_end, last_input_start, last_input_end = end, input_start, input_end
    require(windows[0][2] == 0 and abs(duration - last_end) <= 1 and abs(duration - last_input_end) <= 1, issue)
    return windows


def read_voice_match_evidence(db, scope, analysis_attempt, analysis_finished):
    rows = db.execute(f"""
        SELECT m.speaker_label, m.status, m.failure_code, m.contact, m.enrollment AS source_enrollment,
               m.match_profile, m.speaker_model_id,
               m.speaker_model_revision, m.review_threshold, m.candidate_threshold, m.match_margin, m.score IS NOT NULL AS scored,
               m.source_segment AS probe_segment, receipt.probe_candidates,
               receipt.record_timer_id AS timer_id, receipt.timer_status, receipt.analysis_job_id, receipt.finished_at,
               receipt.gallery_sha256, COALESCE(receipt.gallery_versions, 0) AS gallery_versions,
               receipt.selection_sha256, COALESCE(receipt.selection_versions, 0) AS selection_versions,
               COALESCE(receipt.matching_timers, 0) AS matching_timers
        FROM speaker_voice_match m
        {CURRENT_VOICE_MATCH_RECEIPT}
        WHERE m.recording = %s AND m.tenant_id = %s AND m.deleted = FALSE
        ORDER BY m.id
    """, (analysis_attempt, analysis_finished, *scope[:2])).fetchall()
    require(all(row["matching_timers"] <= 1 for row in rows), Issue.DUPLICATE_MATCH_JOB)
    return rows


def voice_match_completion(matches):
    counts = Counter(scheduled=0, completed=0, no_probe=0, pending=0, missing_receipt=0)
    last_finished = None
    for row in matches:
        if row["timer_id"] is None:
            reason = "no_probe" if row["failure_code"] == "recorder.voice_sample_unavailable" else "missing_receipt"
            counts[reason] += 1
            continue
        counts["scheduled"] += 1
        if row["finished_at"] is not None:
            counts["completed"] += 1
            last_finished = max(last_finished or 0, row["finished_at"])
        elif row["analysis_job_id"] is not None and row["timer_status"] in {"scheduled", "leased"}:
            counts["pending"] += 1
        else:
            counts["missing_receipt"] += 1
    if counts["pending"] or counts["missing_receipt"]:
        last_finished = None
    return counts, last_finished


def validate_voice_profile_parameters(parameters):
    model, revision, review, candidate, margin = (parameters[key] for key in VOICE_PROFILE_PARAMETERS)
    require(all(isinstance(value, str) and value.strip() for value in (model, revision))
            and all(type(value) in {int, float} and isfinite(value) for value in (review, candidate, margin))
            and -1 <= review < candidate <= 1 and 0 < margin <= 2,
            Issue.MISSING_PROFILE_PARAMETERS)
    return model, revision, review, candidate, margin


def load_calibration_evidence(path, expected_profile):
    raw = path.read_bytes()
    report = json.loads(raw)
    require(isinstance(report, dict) and type(report.get("version")) is int
            and report["version"] == CALIBRATION_REPORT_VERSION and report.get("status") == "passed"
            and report.get("probe_source") == CALIBRATION_PROBE_SOURCE
            and report.get("enrollment_vector_source") == CALIBRATION_VECTOR_SOURCE
            and valid_sha256(report.get("reference_corpus_sha256")),
            Issue.INVALID_CALIBRATION_REPORT)
    require(valid_calibration_score_evidence(report), Issue.INVALID_CALIBRATION_COUNTS)
    evaluation_id, profile = report.get("evaluation_id"), report.get("profile")
    require(valid_sha256(evaluation_id) and isinstance(profile, dict) and profile.get("evaluation_id") == evaluation_id
            and profile.get("key") == expected_profile == "campp-" + evaluation_id[:24]
            and all(profile.get(field) == report.get(field) for field in ("model_id", "model_revision", "quality_version"))
            and isinstance(profile.get("quality_version"), str) and profile["quality_version"].strip(),
            Issue.CALIBRATION_PROFILE_MISMATCH)
    gallery = report.get("enrollment_gallery_sha256")
    require(valid_sha256(gallery), Issue.MISSING_CALIBRATION_GALLERY)
    wavs = {}
    for split in ("calibration", "validation"):
        digests = report.get(f"{split}_wav_sha256")
        require(isinstance(digests, list) and digests and all(valid_sha256(digest) for digest in digests)
                and len(set(digests)) == len(digests), Issue.INVALID_CALIBRATION_DIGESTS, split=split)
        wavs[split] = frozenset(digests)
    require(wavs["calibration"].isdisjoint(wavs["validation"]), Issue.OVERLAPPING_CALIBRATION_SPLITS)
    parameters = validate_voice_profile_parameters({
        "speaker_model_id": profile.get("model_id"), "speaker_model_revision": profile.get("model_revision"),
        "review_threshold": profile.get("review_threshold"), "candidate_threshold": profile.get("candidate_threshold"),
        "match_margin": profile.get("minimum_gap"),
    })
    return CalibrationEvidence(
        evaluation_id=evaluation_id,
        report_sha256=hashlib.sha256(raw).hexdigest(),
        parameters=parameters,
        quality_version=profile["quality_version"],
        enrollment_gallery_sha256=gallery,
        calibration_wavs=wavs["calibration"],
        validation_wavs=wavs["validation"],
        device_distances=frozenset((group["device"], group["distance_cm"]) for group in report["validation"]["by_device_distance"]),
        limits=report["limits"],
    )


def usable_voice_score(row):
    # Reference warnings are listening cues. Keep scored comparisons and
    # their receipt checks in the evaluation, including incorrect candidates.
    return row["scored"] and (not row["failure_code"] or (
        row["failure_code"] in {"recorder.voice_review_disagreement", "recorder.voice_reference_conflict"}
        and row["status"] == "reference") or (
        row["failure_code"] == "recorder.voice_single_source_lead"
        and row["status"] in {"reference", "candidate", "review"}))


def unresolved_voice_reason(label, row):
    if label is None:
        return "speaker_not_mapped"
    if row is None:
        return "match_record_missing"
    if row["failure_code"] and not usable_voice_score(row):
        return row["failure_code"]
    if row["status"] == "reference":
        return "similarity_only"
    return "decision_unavailable"


def score_identity(matches, voice, mapping, reference, probes):
    require(not any(row["status"] == "queued" for row in matches), Issue.PENDING_VOICE_MATCH)
    by_label = {row["speaker_label"]: row for row in matches}
    require(len(by_label) == len(matches), Issue.DUPLICATE_VOICE_MATCH)
    require(all(not row["match_profile"] or row["match_profile"] == voice["profile"] for row in matches),
            Issue.PROFILE_MISMATCH)
    decisions = {label: row for label, row in by_label.items() if row["match_profile"] == voice["profile"]}
    parameters = {validate_voice_profile_parameters(row) for row in decisions.values()}
    require(len(parameters) <= 1, Issue.MIXED_RECORDING_PROFILES)
    require(all(valid_sha256(row["gallery_sha256"]) for row in matches if row["scored"] or row["match_profile"]),
            Issue.MISSING_GALLERY_RECEIPT)
    galleries = {row["gallery_sha256"] for row in matches if row["gallery_versions"]}
    require(all(row["gallery_versions"] <= 1 for row in matches) and len(galleries) <= 1
            and all(valid_sha256(digest) for digest in galleries),
            Issue.UNSTABLE_GALLERY)
    totals = Counter(known_profiled=0, unknown_profiled=0)
    reasons = {"known": Counter(), "unknown": Counter()}
    probes_by_label = {probe["speaker_label"]: probe for probe in probes}
    profiled_labels, profiled_speakers = {}, set()
    # Diarization may split a speaker across windows. Score each decision
    # against the annotation at the actual selected audio, regardless of its label.
    for label, decision in decisions.items():
        probe = probes_by_label.get(label, {})
        alias = probe.get("reference_speaker")
        if alias is None or not usable_voice_score(decision):
            continue
        expected = voice["contacts"].get(alias)
        group = "known" if expected else "unknown"
        if decision["status"] == "candidate" and decision["contact"]:
            outcome = "correct" if decision["contact"] == expected else "misidentified"
        elif decision["status"] in {"unknown", "review"}:
            outcome = "rejected" if decision["status"] == "unknown" else "review"
        else:
            continue
        totals[group] += 1
        totals[f"{group}_profiled"] += 1
        totals[f"{group}_{outcome}"] += 1
        profiled_labels[label] = outcome
        profiled_speakers.add(alias)
    for alias in sorted({segment["speaker"] for segment in reference} - profiled_speakers):
        group = "known" if alias in voice["contacts"] else "unknown"
        label = mapping.get(alias)
        decision = decisions.get(label)
        reason = unresolved_voice_reason(label, by_label.get(label))
        if decision is not None and usable_voice_score(decision):
            probe = probes_by_label.get(label, {})
            if probe.get("reference_speaker") is None:
                reason = probe.get("outcome", "missing_evidence")
            elif probe["reference_speaker"] != alias:
                reason = "probe_selects_different_speaker"
        totals[group] += 1
        totals[f"{group}_unresolved"] += 1
        reasons[group][reason] += 1
    totals["unmapped_candidates"] = sum(row["status"] == "candidate" and usable_voice_score(row) and bool(row["contact"])
                                        for label, row in decisions.items() if label not in profiled_labels)
    return totals, reasons, next(iter(parameters), None), next(iter(galleries), None), profiled_labels


def profiled_enrollment_sources(matches, probes):
    enrollment_by_label = {row["speaker_label"]: row["source_enrollment"] for row in matches}
    verified = [probe for probe in probes if probe.get("identity_outcome") == "correct"]
    return [(probe["reference_speaker"], enrollment_by_label[probe["speaker_label"]], probe)
            for probe in sorted(verified, key=lambda item: (item["start_ms"], item["speaker_label"]))
            if enrollment_by_label[probe["speaker_label"]]]


def read_enrollment_gallery(db, scope):
    return db.execute("""
        SELECT e.voiceprint_enrollment_id, v.voiceprint_embedding_id, e.contact, e.start_ms, e.end_ms,
               e.speaker_model_id, e.speaker_model_revision, e.quality_revision
        FROM voiceprint_enrollment e
        JOIN contact c ON c.contact_id = e.contact AND c.tenant_id = e.tenant_id
            AND c.deleted = FALSE AND c.status = 'active' AND c.voice_authorized_at > 0
            AND c.voice_consent_epoch = e.consent_epoch
        JOIN speaker_assignment a ON a.speaker_assignment_id = e.assignment AND a.tenant_id = e.tenant_id
            AND a.recording = e.recording AND a.deleted = FALSE AND a.contact = e.contact AND a.revision = e.assignment_revision
        JOIN voiceprint_embedding v ON v.enrollment = e.voiceprint_enrollment_id AND v.tenant_id = e.tenant_id
            AND v.deleted = FALSE AND v.vector_encoding = 'aesgcm_l2_f32le_v1'
        WHERE e.recording = %s AND e.tenant_id = %s AND e.owner_user_id = %s AND e.deleted = FALSE AND e.status = 'registered'
    """, scope).fetchall()


def enrollment_bounds(rows):
    return {row["voiceprint_enrollment_id"]: (row["start_ms"], row["end_ms"]) for row in rows}


def read_active_enrollments(db, scope):
    return enrollment_bounds(read_enrollment_gallery(db, scope))


def original_enrollment_scope(db, original_id, evaluated_scope, evaluated_wav, case, *, time_zone, audio_root):
    original_scope, original, _, _ = read_recording(
        db, {"id": original_id}, case, measure_voice_timing=False, time_zone=time_zone, audio_root=audio_root,
    )
    require(original_scope[1:] == evaluated_scope[1:], Issue.ENROLLMENT_OWNER_MISMATCH)
    require(original["normalized_wav_sha256"] == evaluated_wav,
            Issue.ENROLLMENT_AUDIO_MISMATCH, case=case["id"])
    return original_scope


def voice_gallery_fingerprint(entries):
    keys = []
    for enrollment, embedding, contact in entries:
        require(all(identifier(value) for value in (enrollment, embedding, contact)), Issue.INVALID_GALLERY_ID)
        # Same ID encoding as RankVoiceScores. These IDs are restricted to ASCII identifiers.
        keys.append(f'"{enrollment}":"{embedding}":"{contact}"\n')
    require(keys and len(keys) == len(set(keys)), Issue.INVALID_GALLERY)
    return hashlib.sha256("".join(sorted(keys)).encode()).hexdigest()


def verify_gallery_sources(sources, observed_gallery):
    entries, clips = [], []
    for row, wav in sources:
        enrollment, embedding, contact = (row[key] for key in ("voiceprint_enrollment_id", "voiceprint_embedding_id", "contact"))
        start, end = row["start_ms"], row["end_ms"]
        require(valid_sha256(wav)
                and type(start) is int and type(end) is int and 0 <= start < end,
                Issue.INVALID_GALLERY_SOURCE)
        entries.append((enrollment, embedding, contact))
        clips.append(f"{contact}:{wav}:{start}:{end}\n")
    require(valid_sha256(observed_gallery) and voice_gallery_fingerprint(entries) == observed_gallery,
            Issue.ENROLLMENT_GALLERY_MISMATCH)
    return hashlib.sha256(("recorder-voice-gallery-sources-v1\n" + "".join(sorted(clips))).encode()).hexdigest()


def score_enrollment_samples(samples, duration, reference_overlap_ranges):
    ends = [end for _, end in reference_overlap_ranges]
    counts = Counter(registered_samples=0, overlapping_samples=0, sample_ms=0, overlap_ms=0)
    for start, end in samples:
        require(interval(start, end, duration), Issue.MISSING_ENROLLMENT_INTERVAL)
        index = bisect_right(ends, start)
        overlap = 0
        while index < len(reference_overlap_ranges):
            overlap_start, overlap_end = reference_overlap_ranges[index]
            if overlap_start >= end:
                break
            overlap += min(end, overlap_end) - max(start, overlap_start)
            index += 1
        counts["registered_samples"] += 1
        counts["overlapping_samples"] += int(overlap > 0)
        counts["sample_ms"] += end - start
        counts["overlap_ms"] += overlap
    return counts


def reference_voice(reference, start, end, expected, minimum_activity_ms):
    segments = [{"speaker": segment["speaker"], "start_ms": max(start, segment["start_ms"]),
                 "end_ms": min(end, segment["end_ms"])} for segment in reference
                if segment["start_ms"] < end and segment["end_ms"] > start]
    counts, _, _ = diarization(segments, [])
    speakers = {segment["speaker"] for segment in segments}
    activity = counts["reference_speaker_ms"]
    overlap = counts["overlap_reference_ms"]
    result = {"start_ms": start, "end_ms": end, "overlap_ms": overlap}
    if overlap:
        outcome = "mixed"
    elif len(speakers) > 1:
        outcome = "multiple_speakers"
    elif activity < minimum_activity_ms or activity * 2 < end - start:
        outcome = "insufficient_reference"
    else:
        speaker = next(iter(speakers))
        result["reference_speaker"] = speaker
        outcome = "same" if expected == speaker else "different"
    return {**result, "outcome": outcome}


def selected_match_interval(row, duration):
    if row["finished_at"] is None or not row["probe_segment"] or not isinstance(row["probe_candidates"], str):
        return None
    try:
        candidates = json.loads(row["probe_candidates"])
    except ValueError:
        return None
    if not isinstance(candidates, list):
        return None
    bounds = [(probe.get("start_ms"), probe.get("end_ms")) for probe in candidates
              if isinstance(probe, dict) and probe.get("segment_id") == row["probe_segment"]]
    bounds = [pair for pair in bounds if interval(*pair, duration)]
    if len(bounds) > 1:
        # Several windows can start inside the same transcript segment.
        receipt = row.get("selection_sha256")
        bounds = [pair for pair in bounds if receipt and selection_digest(row, pair) == receipt]
    return bounds[0] if len(bounds) == 1 else None


def selection_digest(row, bounds):
    ids = (row["source_enrollment"], row["contact"], row["probe_segment"])
    if not all(isinstance(value, str) and REFERENCE_ID.fullmatch(value) for value in ids):
        return None
    selection = "\n".join(("recorder-voice-match-selection-v1", *ids, str(bounds[0]), str(bounds[1]), ""))
    return hashlib.sha256(selection.encode("ascii")).hexdigest()


def match_selection_sha256(row, duration):
    bounds = selected_match_interval(row, duration)
    return selection_digest(row, bounds) if bounds is not None else None


def require_verified_match_selections(matches, duration):
    verified = 0
    for row in matches:
        if usable_voice_score(row):
            expected = match_selection_sha256(row, duration)
            require(expected is not None and row["selection_versions"] == 1 and row["selection_sha256"] == expected,
                    Issue.MATCH_SELECTION_MISMATCH)
            verified += 1
    return verified


def score_voice_match_probes(matches, mapping, reference, duration):
    aliases = {label: alias for alias, label in mapping.items()}
    results = []
    for row in matches:
        if not usable_voice_score(row):
            continue
        label = row["speaker_label"]
        bounds = selected_match_interval(row, duration)
        if bounds is None:
            results.append({"speaker_label": label, "outcome": "missing_evidence"})
            continue
        alias = aliases.get(label)
        result = reference_voice(reference, *bounds, alias, MIN_VOICED_MS)
        if alias is None and result["outcome"] == "different":
            result["outcome"] = "speaker_not_mapped"
        results.append({"speaker_label": label, **result})
    return results


def long_gap_identity_evidence(db, scope, probes, reference, contacts, matches, duration, acceptance):
    known_probes = defaultdict(list)
    for probe in probes:
        alias = probe.get("reference_speaker")
        if alias in contacts and probe.get("identity_outcome"):
            known_probes[alias].append(probe)
    if not any(len(items) > 1 for items in known_probes.values()):
        return [], []

    windows = read_analysis_windows(db, scope, duration)
    if len(windows) < 2:
        return [], []
    if not acceptance:
        require_verified_match_selections(matches, duration)
    starts = [window[0] for window in windows]
    boundaries = []
    for index, (previous, following) in enumerate(zip(windows, windows[1:])):
        shared_start, shared_end = following[2], previous[3]
        shared_speakers = {segment["speaker"] for segment in reference
                           if shared_start < shared_end and segment["start_ms"] < shared_end and shared_start < segment["end_ms"]}
        boundaries.append({"after_window": index, "input_overlap_ms": [shared_start, shared_end],
                           "shared_reference_speakers": sorted(shared_speakers)})
    pairs = []
    for alias, items in sorted(known_probes.items()):
        positioned = []
        for probe in sorted(items, key=lambda item: (item["start_ms"], item["end_ms"], item["speaker_label"])):
            index = bisect_right(starts, probe["start_ms"]) - 1
            if index >= 0 and probe["end_ms"] <= windows[index][1]:
                positioned.append((index, probe))
        if len(positioned) < 2 or positioned[0][0] == positioned[-1][0]:
            continue
        (first_index, first), (last_index, last) = positioned[0], positioned[-1]
        if first["speaker_label"] == last["speaker_label"]:
            continue
        # A speaker's own shared utterance can align that label across windows.
        boundary = next((item for item in boundaries[first_index:last_index] if alias not in item["shared_reference_speakers"]), None)
        if boundary is None:
            continue
        pairs.append({
            "speaker": alias,
            "gap_ms": last["start_ms"] - first["end_ms"],
            "unshared_boundary": boundary,
            "probes": [dict(probe, window=index, input_start_ms=windows[index][2], input_end_ms=windows[index][3])
                       for index, probe in ((first_index, first), (last_index, last))],
        })
    return windows, pairs


def score_enrollment_trial(db, scope, case, trial, active_enrollments):
    segment = db.execute("""
        SELECT start_ms, end_ms, speaker_label FROM transcript_segment
        WHERE recording = %s AND tenant_id = %s AND transcript_segment_id = %s AND deleted = FALSE
    """, (*scope[:2], trial["segment_id"])).fetchone()
    duration, reference = case["duration_ms"], case["segments"]
    require(segment and interval(segment["start_ms"], segment["end_ms"], duration),
            Issue.INVALID_CONFIRMATION)
    start, end = segment["start_ms"], segment["end_ms"]
    confirmation = reference_voice(reference, start, end, trial["speaker"], 1)
    result = {"speaker": trial["speaker"], "confirmation": confirmation, "status": "not_scheduled"}
    # Runtime stores the original action idempotency key as the operation reference.
    # The record timer uses its own ID as that key.
    job = db.execute("""
        SELECT t.status AS timer_status, o.status AS operation_status, o.error_code, e.voiceprint_enrollment_id,
               t.payload_json AS confirmation_payload,
               (NULLIF(o.result_json, '')::jsonb #>> '{output,enrollment}') AS receipt_enrollment,
               (NULLIF(o.result_json, '')::jsonb #>> '{output,confirmation_segment_id}') AS receipt_confirmation,
               (NULLIF(o.result_json, '')::jsonb #>> '{output,status}') AS receipt_status,
               (NULLIF(o.result_json, '')::jsonb #>> '{output,failure_code}') AS receipt_failure,
               e.attempts, e.source_segment,
               e.speaker_model_id, e.speaker_model_revision, e.quality_revision
        FROM record_timer t
        JOIN voiceprint_enrollment e ON e.tenant_id = t.tenant_id AND e.recording = t.record_id
             AND e.voiceprint_enrollment_id = (t.payload_json::jsonb ->> 'enrollment_id') AND e.deleted = FALSE
        LEFT JOIN _operations o ON o.tenant_id = t.tenant_id AND o.resource_id = t.record_id AND o.action_key = t.target_key
             AND o.owner = 'action' AND o.kind = 'action.execution' AND o.reference = t.record_timer_id
        WHERE t.record_id = %s AND t.tenant_id = %s AND t.deleted = FALSE AND t.object_key = 'recording'
              AND t.target_key = 'recording.process_voiceprint' AND e.contact = %s
              AND (t.payload_json::jsonb ->> 'confirmation_segment_id') = %s
        ORDER BY t.id DESC LIMIT 1
    """, (*scope[:2], trial["contact_id"], trial["segment_id"])).fetchone()
    if job is None:
        assignment = db.execute("""
            SELECT 1 FROM speaker_assignment WHERE recording = %s AND tenant_id = %s AND deleted = FALSE
            AND speaker_label = %s AND contact = %s
        """, (*scope[:2], segment["speaker_label"], trial["contact_id"])).fetchone()
        require(assignment, Issue.MISSING_CONTACT_LABEL)
        return result, None
    payload = json.loads(job["confirmation_payload"])
    confirmed_start, confirmed_end = payload.get("confirmation_start_ms"), payload.get("confirmation_end_ms")
    require(type(confirmed_start) is int and type(confirmed_end) is int and (confirmed_start, confirmed_end) == (start, end),
            Issue.CONFIRMATION_TIME_MISMATCH)
    require(job["timer_status"] in {"fired", "failed", "cancelled"}, Issue.PENDING_ENROLLMENT)
    if job["timer_status"] != "fired":
        result.update(status="job_failed" if job["timer_status"] == "failed" else "cancelled",
                      failure_code=job["error_code"] or None)
        return result, None
    require(job["operation_status"] == "succeeded" and job["receipt_enrollment"] == job["voiceprint_enrollment_id"]
            and job["receipt_confirmation"] == trial["segment_id"]
            and job["receipt_status"] in {"registered", "failed", "rejected", "cancelled"},
            Issue.MISSING_ENROLLMENT_RECEIPT)
    result.update(status=job["receipt_status"], failure_code=job["receipt_failure"])
    if result["status"] == "registered":
        bounds = active_enrollments.get(job["voiceprint_enrollment_id"])
        if bounds is None:
            result["status"] = "inactive"
            return result, None
        sample_start, sample_end = bounds
        attempt = payload.get("attempt")
        require(type(attempt) is int and job["attempts"] == attempt and job["source_segment"]
                and interval(sample_start, sample_end, duration), Issue.INVALID_ENROLLMENT_INTERVAL)
        result["sample"] = reference_voice(reference, sample_start, sample_end, trial["speaker"], MIN_VOICED_MS)
        result["sample"]["disjoint_from_confirmation"] = sample_end <= start or end <= sample_start
        result["model"] = {field: job[field] for field in ("speaker_model_id", "speaker_model_revision", "quality_revision")}
        return result, job["voiceprint_enrollment_id"]
    return result, None


def usable_enrollment_trial(trial):
    return (trial.get("status") == "registered" and trial.get("sample", {}).get("outcome") == "same"
            and trial["confirmation"]["outcome"] == "same")


def summarize_enrollment_trials(trials):
    counts = Counter(trials=len(trials), registered=0, usable=0, usable_with_disjoint_confirmation=0)
    for trial in trials:
        counts[f"status_{trial['status']}"] += 1
        confirmation = trial["confirmation"]["outcome"]
        counts[f"confirmation_{confirmation}"] += 1
        if sample := trial.get("sample"):
            counts["registered"] += 1
            counts[f"registered_{sample['outcome']}"] += 1
            if usable_enrollment_trial(trial):
                counts["usable"] += 1
                counts["usable_with_disjoint_confirmation"] += sample["disjoint_from_confirmation"]
    return dict(counts, usable_rate=ratio(counts["usable"], counts["trials"]),
                mixed_rate=ratio(counts["registered_mixed"], counts["registered"]),
                multiple_speakers_rate=ratio(counts["registered_multiple_speakers"], counts["registered"]),
                wrong_speaker_rate=ratio(counts["registered_different"], counts["registered"]))


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def long_gap_pair_correct(pair):
    return len(pair["probes"]) == 2 and all(probe["identity_outcome"] == "correct" for probe in pair["probes"])


def has_verified_long_gap(cases, captures):
    # A re-upload has a new recording ID but retains the corpus case of its original capture.
    return any(long_gap_pair_correct(pair)
               for key, row in cases.items() if key in captures
               for pair in row.get("long_gap_identity", []))


def summarize_long_gap_identity(pairs):
    return {
        "pairs": len(pairs),
        "both_correct": sum(long_gap_pair_correct(pair) for pair in pairs),
        "with_misidentification": sum(any(probe["identity_outcome"] == "misidentified" for probe in pair["probes"])
                                      for pair in pairs),
    }


def summarize(rows, with_voice):
    reference = sum(row["asr"]["reference_chars"] for row in rows)
    edits = sum(row["asr"]["edit_count"] for row in rows)
    speaker_reference = sum(row["asr"]["speaker_attributed_reference_chars"] for row in rows)
    speaker_edits = sum(row["asr"]["speaker_attributed_edit_count"] for row in rows)
    speaker = Counter()
    identities = Counter()
    reasons = {"known": Counter(), "unknown": Counter()}
    enrollments = Counter()
    voice_jobs = Counter()
    for row in rows:
        speaker.update(row["diarization"])
        enrollments.update(row["enrollment"])
        voice_jobs.update(row.get("voice_match_jobs", {}))
        if with_voice and "identity" in row:
            identities.update(row["identity"])
            for group, counts in reasons.items():
                counts.update(row["identity_unresolved_reasons"][group])
    diarization_rate = ratio(speaker["missed_ms"] + speaker["false_alarm_ms"] + speaker["confusion_ms"],
                             speaker["reference_speaker_ms"])
    times = {}
    for field in TIME_METRICS:
        values = sorted(row["time"][field] for row in rows if row["time"].get(field) is not None)
        if values:
            times[field] = {"count": len(values), "p50": values[(len(values) - 1) // 2],
                            "p95": values[(95 * len(values) - 1) // 100], "max": values[-1]}
    report = {
        "samples": len(rows), "failures": sum(row["status"] == "failed" for row in rows),
        "asr": {"reference_chars": reference, "edit_count": edits, "cer": ratio(edits, reference),
                "speaker_attributed_reference_chars": speaker_reference, "speaker_attributed_edit_count": speaker_edits,
                "cpcer": ratio(speaker_edits, speaker_reference)},
        "diarization": dict(speaker, der=diarization_rate,
                            overlap_recall=ratio(speaker["overlap_detected_ms"], speaker["overlap_reference_ms"]),
                            overlap_precision=ratio(speaker["overlap_detected_ms"], speaker["overlap_predicted_ms"])),
        "enrollment": dict(enrollments, overlapping_sample_rate=ratio(enrollments["overlapping_samples"], enrollments["registered_samples"]),
                           overlap_fraction=ratio(enrollments["overlap_ms"], enrollments["sample_ms"])),
        "time": times,
    }
    if voice_jobs:
        report["voice_match_jobs"] = dict(voice_jobs)
    if any("voice_match_probes" in row for row in rows):
        probes = Counter(probe["outcome"] for row in rows for probe in row.get("voice_match_probes", []))
        report["voice_match_probes"] = {
            "total": sum(probes.values()), **{outcome: probes[outcome] for outcome in VOICE_PROBE_OUTCOMES},
        }
    if any("long_gap_identity" in row for row in rows):
        pairs = [pair for row in rows for pair in row.get("long_gap_identity", [])]
        report["long_gap_identity"] = summarize_long_gap_identity(pairs)
    if with_voice:
        known = identities["known"] if identities["known_profiled"] else 0
        unknown = identities["unknown"] if identities["unknown_profiled"] else 0
        candidates = sum(identities[key] for key in (
            "known_correct", "known_misidentified", "unknown_misidentified", "unmapped_candidates",
        ))
        report["identity"] = dict(
            identities,
            candidate_count=candidates,
            candidate_precision=ratio(identities["known_correct"], candidates),
            unresolved_reasons={group: dict(sorted(counts.items())) for group, counts in reasons.items()},
            known_profile_coverage=ratio(identities["known_profiled"], identities["known"]),
            unknown_profile_coverage=ratio(identities["unknown_profiled"], identities["unknown"]),
            known_candidate_accuracy=ratio(identities["known_correct"], known),
            known_rejection_rate=ratio(identities["known_rejected"], known),
            known_misidentification_rate=ratio(identities["known_misidentified"], known),
            unknown_rejection_rate=ratio(identities["unknown_rejected"], unknown),
            unknown_misidentification_rate=ratio(identities["unknown_misidentified"], unknown),
        )
        if any("identity_people" in row for row in rows):
            trials = Counter(group for row in rows for group in row.get("identity_people", {}).values())
            report["identity"].update(known_independent_trials=trials["known"], unknown_independent_trials=trials["unknown"])
    trials = [trial for row in rows for trial in row.get("enrollment_trials", [])]
    if trials:
        report["enrollment_trials"] = summarize_enrollment_trials(trials)
    return report


def summarize_by_distance(groups, with_voice):
    return {str(distance) if distance is not None else "distance_unrecorded": summarize(rows, with_voice)
            for distance, rows in sorted(groups.items(), key=lambda item: item[0] or 0)}


def pickup_distance(distance):
    return f"{distance} cm" if distance is not None else "unspecified distance"


def require_product_pickup_coverage(conditions, calibrated):
    for device, distance in sorted(conditions, key=lambda pair: (pair[0], pair[1] or 0)):
        require((device, distance) in calibrated, Issue.UNCALIBRATED_CONDITION,
                device=device, distance=pickup_distance(distance))
    require_product_pickup_endpoints(conditions)


def require_product_pickup_endpoints(conditions):
    for device in sorted({device for device, _ in conditions}):
        missing = [pickup_distance(cm) for cm in PRODUCT_PICKUP_DISTANCES_CM if (device, cm) not in conditions]
        require(not missing, Issue.MISSING_PICKUP_DISTANCE, device=device, missing=", ".join(missing))


def require_product_identity_limits(cases, limits):
    require(valid_score_limits(limits), Issue.MISSING_SCORE_LIMITS)
    minimum = limits["min_cases_per_group"]
    overall = {"known": Counter(), "unknown": Counter()}
    conditions = defaultdict(lambda: {"known": Counter(), "unknown": Counter()})
    for case_id, case in cases.items():
        if not {"identity", "identity_condition", "identity_people"} & case.keys() and not case.get("voice_match_probes"):
            continue
        condition = case.get("identity_condition")
        identity = case.get("identity")
        reasons = case.get("identity_unresolved_reasons")
        require(all(isinstance(value, dict) for value in (condition, identity, reasons)),
                Issue.MISSING_IDENTITY_COUNTS, case=case_id)
        device, distance = condition.get("device"), condition.get("distance_cm")
        require(isinstance(device, str) and device.strip() and (distance is None or type(distance) is int and distance > 0),
                Issue.INVALID_PICKUP_CONDITION, case=case_id)
        unmapped = identity.get("unmapped_candidates", 0)
        require(type(unmapped) is int and unmapped >= 0, Issue.INVALID_CANDIDATE_COUNT, case=case_id)
        probes = case.get("voice_match_probes")
        require(isinstance(probes, list) and all(isinstance(row, dict)
                and identifier(row.get("speaker_label")) and row.get("identity_outcome") in (None, *VOICE_IDENTITY_OUTCOMES)
                for row in probes) and len({row["speaker_label"] for row in probes}) == len(probes),
                Issue.INVALID_PROBE_DECISIONS, case=case_id)
        people = case.get("identity_people")
        require(isinstance(people, dict)
                and all(identifier(alias) and group in ("known", "unknown") for alias, group in people.items()),
                Issue.INVALID_IDENTITY_ROSTER, case=case_id)
        trials = Counter(people.values())
        assessed = {"known": set(), "unknown": set()}
        decision_counts = {"known": Counter(), "unknown": Counter()}
        for probe in probes:
            if (outcome := probe.get("identity_outcome")) is not None:
                alias = probe.get("reference_speaker")
                require(identifier(alias) and alias in people, Issue.UNLISTED_SPEAKER, case=case_id)
                group = people[alias]
                assessed[group].add(alias)
                decision_counts[group][outcome] += 1
        for group in ("known", "unknown"):
            total = identity.get(group, 0)
            profiled = identity.get(f"{group}_profiled", 0)
            unresolved = identity.get(f"{group}_unresolved", 0)
            correct, misidentified, rejected, review = (identity.get(f"{group}_{outcome}", 0) for outcome in VOICE_IDENTITY_OUTCOMES)
            missing = reasons.get(group)
            require(all(type(value) is int and value >= 0 for value in (total, profiled, unresolved, correct, misidentified, rejected, review))
                    and profiled == correct + misidentified + rejected + review and total == profiled + unresolved
                    and trials[group] == len(assessed[group]) + unresolved
                    and (group == "known" or correct == 0) and isinstance(missing, dict)
                    and all(type(value) is int and value >= 0 for value in missing.values()) and sum(missing.values()) == unresolved,
                    Issue.INCONSISTENT_IDENTITY_COUNTS, case=case_id)
            require(all(decision_counts[group][outcome] == identity.get(f"{group}_{outcome}", 0) for outcome in VOICE_IDENTITY_OUTCOMES),
                    Issue.PROBE_COUNTS_MISMATCH, case=case_id)
            counts = {"total": total, "correct_candidate": correct, "rejected": rejected,
                      "false_candidate": misidentified + (unmapped if total else 0),
                      "independent_trials": trials[group],
                      "quality_rejected": sum(missing.get(code, 0) for code in VOICE_QUALITY_REJECTIONS)}
            overall[group].update(counts)
            conditions[device, distance][group].update(counts)
    require(passes_score_limits(overall, limits), Issue.OVERALL_LIMITS_FAILED)
    for (device, distance), counts in conditions.items():
        label = pickup_distance(distance)
        for group in ("known", "unknown"):
            trials = counts[group]["independent_trials"]
            require(trials == 0 or trials >= minimum,
                    Issue.INSUFFICIENT_TRIALS,
                    device=device, distance=label, actual=trials, group=group, minimum=minimum)
        require(passes_score_limits(counts, limits, require_both=False),
                Issue.CONDITION_LIMITS_FAILED, device=device, distance=label)
    return set(conditions)


def ordered_turns(sample):
    return sorted(sample["segments"], key=lambda item: (item["start_ms"], item["end_ms"]))


def turn_signature(sample):
    turns = ordered_turns(sample)
    require(turns, Issue.MISSING_REFERENCE_TURNS, case=sample["id"])
    origin = turns[0]["start_ms"]
    signature = [(turn["start_ms"] - origin, turn["end_ms"] - origin, turn["speaker"], normalize_text([turn]))
                 for turn in turns]
    require(all(row[3] for row in signature) and "".join(row[3] for row in signature) == normalize_text(turns),
            Issue.INVALID_REFERENCE_TURNS, case=sample["id"])
    return signature


def load_device_pairs(path, cases):
    pairs = read_object(path, {"version", "pairs"})["pairs"]
    require(isinstance(pairs, list) and pairs, Issue.INVALID_DEVICE_PAIRS)
    names, seen = set(), set()
    for pair in pairs:
        require(isinstance(pair, dict) and pair.keys() == {"id", "left", "right"}
                and all(identifier(key) for key in pair.values()), Issue.INVALID_DEVICE_PAIR)
        name, left, right = pair["id"], pair["left"], pair["right"]
        require(name not in names and left != right and {left, right} <= cases.keys() - seen,
                Issue.DUPLICATE_OR_UNKNOWN_PAIR, pair=name)
        a, b = cases[left], cases[right]
        require((a["device"], a["distance_cm"]) != (b["device"], b["distance_cm"]),
                Issue.IDENTICAL_DEVICE_PAIR, pair=name)
        require(a["environment"] == b["environment"] and a["recorded_on"] == b["recorded_on"]
                and sorted(a["participants"]) == sorted(b["participants"]) and turn_signature(a) == turn_signature(b),
                Issue.INCONSISTENT_DEVICE_PAIR, pair=name)
        names.add(name)
        seen.update((left, right))
    require(seen == cases.keys(), Issue.INCOMPLETE_DEVICE_PAIRS)
    return pairs


def score_turns(sample, hypothesis, mapping, expected, actual, edit_count):
    from rapidfuzz.distance import Levenshtein

    turns = ordered_turns(sample)
    lengths = [len(normalize_text([turn])) for turn in turns]
    boundaries = list(accumulate(lengths))
    # One global alignment preserves the recording CER even when ASR splits or
    # joins sentences. Insertions on a boundary go to the next turn, EOF to the last.
    errors = Counter(min(bisect_right(boundaries, op.src_pos), len(turns) - 1)
                     for op in Levenshtein.editops(expected, actual))
    require(sum(errors.values()) == edit_count, Issue.TURN_EDIT_MISMATCH)
    coverage = matched_speaker_times(turns, hypothesis, mapping)
    return [{"start_ms": turn["start_ms"], "end_ms": turn["end_ms"], "reference_chars": lengths[i],
             "speaker": turn["speaker"], "character_errors": errors[i], "matched_speaker_ms": matched}
            for i, (turn, matched) in enumerate(zip(turns, coverage, strict=True))]


def evaluate(dsn_file, corpus_path, run_path, diagnostic=False, acceptance=False, verify_audio=False, *,
             calibration_report=None, device_pairs=None):
    require(not (diagnostic and acceptance), Issue.DIAGNOSTIC_ACCEPTANCE)
    require(calibration_report is None or acceptance, Issue.UNEXPECTED_CALIBRATION_REPORT)
    cases, run, digest, source, time_zone = load_inputs(corpus_path, run_path, diagnostic)
    pairs = load_device_pairs(device_pairs, cases) if device_pairs is not None else None
    turns = {}
    verify_audio = verify_audio or pairs is not None
    voice = run.get("voice")
    bindings = run["recordings"]
    require(not diagnostic or verify_audio or not any(binding.get("enrollment_trials") for binding in bindings.values()),
            Issue.DIAGNOSTIC_AUDIO_REQUIRED)
    require(acceptance or not any("enrollment_source_id" in binding for binding in bindings.values()),
            Issue.UNEXPECTED_ENROLLMENT_SOURCE)
    coverage = corpus_coverage(cases, voice, diagnostic=diagnostic)
    long_cases = set(coverage["supported_cases"]["long-session"])
    capture_source_cases = {key for key, binding in bindings.items() if "capture_source_id" in binding}
    require(not capture_source_cases or acceptance and capture_source_cases <= long_cases,
            Issue.UNEXPECTED_CAPTURE_SOURCE)
    verified_long_sessions = {}
    enrollment_cases = {key for key, binding in bindings.items() if "enrollment_source_id" in binding}
    calibration = None
    if acceptance:
        require(voice is not None, Issue.MISSING_VOICE_PROFILE)
        require_scenarios(coverage["missing"])
        require(enrollment_cases, Issue.MISSING_ENROLLMENT_SOURCE)
        require(calibration_report is not None, Issue.MISSING_CALIBRATION_REPORT)
        calibration = load_calibration_evidence(calibration_report, voice["profile"])
    result, by_scenario, by_distance, by_device = {}, defaultdict(list), defaultdict(list), defaultdict(list)
    by_device_distance = defaultdict(lambda: defaultdict(list))
    audio_digests = {}
    match_sources, verified_enrollment_sources = {}, {}
    cross_day = {}
    applied_profile = None
    applied_gallery = None
    gallery_sources = []
    gallery_contacts = set(voice["contacts"].values()) if acceptance else set()
    audio_root = configured_audio_root() if acceptance or verify_audio else None
    with read_snapshot(dsn_file) as db:
        owner = None
        for key, case in cases.items():
            binding = bindings[key]
            trials = binding.get("enrollment_trials", [])
            scope, row, hypothesis, matches = read_recording(
                db, binding, case, measure_voice_timing=not diagnostic and key not in enrollment_cases,
                time_zone=time_zone if acceptance else None,
                audio_root=audio_root,
                require_upload_receipt=acceptance or pairs is not None,
            )
            require(owner is None or owner == scope[1:], Issue.MIXED_OWNERS)
            owner = scope[1:]
            require_distinct_recording_audio(audio_digests, key, row["normalized_wav_sha256"])
            if calibration:
                require(row["normalized_wav_sha256"] not in calibration.calibration_wavs,
                        Issue.REUSED_CALIBRATION_AUDIO, case=key)
                require(row["normalized_wav_sha256"] not in calibration.validation_wavs,
                        Issue.REUSED_VALIDATION_AUDIO, case=key)
            row["recording_binding_sha256"] = recording_binding_sha256(scope)
            if acceptance and key in long_cases:
                capture = long_session_capture_evidence(db, binding.get("capture_source_id"), scope, row, case,
                                                        audio_root=audio_root, time_zone=time_zone)
                if capture is not None:
                    verified_long_sessions[key] = capture
            reference = case["segments"]
            expected, actual = normalize_text(reference), normalize_text(hypothesis)
            speaker_chars, speaker_edits = speaker_text_errors(reference, hypothesis)
            row["asr"] = {"reference_chars": len(expected), "edit_count": edit_distance(expected, actual),
                          "speaker_attributed_reference_chars": speaker_chars, "speaker_attributed_edit_count": speaker_edits}
            row["diarization"], mapping, overlaps = diarization(reference, hypothesis)
            if pairs:
                turns[key] = score_turns(case, hypothesis, mapping, expected, actual, row["asr"]["edit_count"])
            if not diagnostic and key not in enrollment_cases:
                row["voice_match_probes"] = score_voice_match_probes(matches, mapping, reference, case["duration_ms"])
            trial_scope = scope
            gallery_enrollments = set()
            if key in enrollment_cases:
                original_id = binding["enrollment_source_id"]
                if original_id != scope[0]:
                    trial_scope = original_enrollment_scope(
                        db, original_id, scope, row["normalized_wav_sha256"], case, time_zone=time_zone, audio_root=audio_root,
                    )
                enrolled = read_enrollment_gallery(db, trial_scope)
                active_enrollments = enrollment_bounds(enrolled)
                require(active_enrollments, Issue.NO_ACTIVE_ENROLLMENTS, case=key)
                model, revision = calibration.parameters[:2]
                for item in enrolled:
                    if (item["speaker_model_id"], item["speaker_model_revision"], item["quality_revision"]) == (model, revision, calibration.quality_version):
                        require(item["contact"] in gallery_contacts, Issue.UNMAPPED_ENROLLMENT, case=key)
                        gallery_sources.append((item, row["normalized_wav_sha256"]))
                        gallery_enrollments.add(item["voiceprint_enrollment_id"])
                row["verified_match_selections"] = 0
                row["voice_gallery_sha256"] = None
            elif row["status"] == "succeeded" and (not diagnostic or trials):
                active_enrollments = read_active_enrollments(db, scope)
            else:
                active_enrollments = {}
            if voice and key not in enrollment_cases:
                if acceptance:
                    row["verified_match_selections"] = require_verified_match_selections(matches, case["duration_ms"])
                probes = row["voice_match_probes"]
                counts, reasons, parameters, gallery, profiled = score_identity(matches, voice, mapping, reference, probes)
                for probe in probes:
                    if outcome := profiled.get(probe["speaker_label"]):
                        probe["identity_outcome"] = outcome
                windows, row["long_gap_identity"] = long_gap_identity_evidence(
                    db, scope, probes, reference, voice["contacts"], matches, case["duration_ms"], acceptance,
                )
                if row["long_gap_identity"]:
                    row["window_bounds_ms"] = [value for window in windows for value in window]
                row.update(identity=counts, identity_unresolved_reasons=reasons, voice_gallery_sha256=gallery)
                require(applied_profile is None or parameters is None or applied_profile == parameters,
                        Issue.MIXED_RUN_PROFILES)
                if calibration and parameters is not None:
                    require(parameters == calibration.parameters, Issue.ACTIVE_PROFILE_MISMATCH, case=key)
                applied_profile = applied_profile or parameters
                if acceptance:
                    row["identity_condition"] = {"device": case["device"], "distance_cm": case["distance_cm"]}
                    row["identity_people"] = {alias: "known" if alias in voice["contacts"] else "unknown"
                                              for alias in sorted({segment["speaker"] for segment in reference})}
                    if profiled:
                        require(valid_sha256(gallery) and (applied_gallery is None or applied_gallery == gallery),
                                Issue.MIXED_GALLERIES)
                        require(gallery == calibration.enrollment_gallery_sha256,
                                Issue.CALIBRATION_GALLERY_MISMATCH, case=key)
                        applied_gallery = gallery
                    match_sources[key] = profiled_enrollment_sources(matches, probes)
            row["enrollment"] = Counter() if diagnostic and not trials else score_enrollment_samples(active_enrollments.values(), case["duration_ms"], overlaps)
            if trials:
                measurements = []
                for trial in trials:
                    measurement, enrollment = score_enrollment_trial(db, trial_scope, case, trial, active_enrollments)
                    measurements.append(measurement)
                    if (enrollment in gallery_enrollments and voice["contacts"].get(trial["speaker"]) == trial["contact_id"]
                            and usable_enrollment_trial(measurement)):
                        verified_enrollment_sources[enrollment] = (key, *active_enrollments[enrollment])
                row["enrollment_trials"] = measurements
            result[key] = row
            for tag in case["scenarios"]:
                by_scenario[tag].append(row)
            by_distance[case["distance_cm"]].append(row)
            by_device[case["device"]].append(row)
            by_device_distance[case["device"]][case["distance_cm"]].append(row)
    if acceptance:
        require(verified_long_sessions, Issue.MISSING_CONTINUOUS_CAPTURE)
        coverage["supported_cases"]["long-session"] = sorted(verified_long_sessions)
    total = summarize(result.values(), voice is not None)
    if voice:
        identity = total["identity"]
        require(applied_profile is not None and (identity["known_profiled"] or identity["unknown_profiled"]),
                Issue.NO_PROFILED_DECISIONS, reasons=identity["unresolved_reasons"])
        if acceptance:
            require(identity["known_profiled"] > 0 and identity["unknown_profiled"] > 0,
                    Issue.MISSING_IDENTITY_GROUP, reasons=identity["unresolved_reasons"])
            cross_day = cross_day_identity_evidence(cases, match_sources, verified_enrollment_sources)
            require(len(cross_day) >= CROSS_DAY_CONTACTS_REQUIRED,
                    Issue.INSUFFICIENT_CROSS_DAY_SPEAKERS, actual=len(cross_day), minimum=CROSS_DAY_CONTACTS_REQUIRED)
            require(total["long_gap_identity"]["pairs"] > 0, Issue.MISSING_LONG_GAP_PAIR)
            require(has_verified_long_gap(result, verified_long_sessions), Issue.NO_VERIFIED_LONG_GAP_MATCH)
            conditions = require_product_identity_limits(result, calibration.limits)
            require_product_pickup_coverage(conditions, calibration.device_distances)
    report = {
        "version": REPORT_VERSION, "corpus_sha256": digest, "voice_profile": voice["profile"] if voice else None,
        "scope": "acceptance" if acceptance else "diagnostic" if diagnostic else "evaluation",
        "corpus_coverage": coverage,
        "voice_profile_parameters": dict(zip(VOICE_PROFILE_PARAMETERS, applied_profile)) if applied_profile else None,
        "voice_enrolled_speakers_sha256": hashlib.sha256(json.dumps(sorted(voice["contacts"].items())).encode()).hexdigest() if voice else None,
        "total": total,
        "by_scenario": {tag: summarize(rows, voice is not None) for tag, rows in sorted(by_scenario.items())},
        "by_distance_cm": summarize_by_distance(by_distance, voice is not None),
        "by_device": {device: summarize(rows, voice is not None) for device, rows in sorted(by_device.items())},
        "by_device_distance": {device: summarize_by_distance(distances, voice is not None)
                               for device, distances in sorted(by_device_distance.items())},
        "cases": result,
    }
    if source:
        report["diagnostic_source"] = source
    if acceptance:
        report["voice_calibration"] = {
            "evaluation_id": calibration.evaluation_id, "report_sha256": calibration.report_sha256,
            "enrollment_gallery_sha256": calibration.enrollment_gallery_sha256,
            "device_distances": [{"device": device, "distance_cm": distance} for device, distance in sorted(calibration.device_distances)],
            "limits": calibration.limits,
        }
        report["time_zone"] = time_zone.key
        report["recording_date_sources"] = dict(Counter(row["recorded_on_source"] for row in result.values()))
        report["long_session_capture"] = verified_long_sessions
        report["enrollment_cases"] = sorted(enrollment_cases)
        report["identity_gallery_sha256"] = applied_gallery
        report["identity_gallery_sources_sha256"] = verify_gallery_sources(gallery_sources, applied_gallery)
        report["identity_gallery_quality_version"] = calibration.quality_version
        require(all(row["voice_gallery_sha256"] in (None, applied_gallery) for row in result.values()),
                Issue.MIXED_GALLERIES)
        report["cross_day_identity"] = cross_day
    if audio_root is not None:
        report["verified_audio_sources"] = dict(Counter(row["audio_evidence"]["source"] for row in result.values()))
    if pairs:
        report["device_comparison"] = compare_device_pairs(pairs, cases, result, turns, voice is not None)
    return report


def comparison_metrics(summary):
    asr, speaker, times = summary["asr"], summary["diarization"], summary["time"]
    metrics = {
        "failures": summary["failures"], "cer": asr["cer"], "cpcer": asr.get("cpcer"), "der": speaker["der"],
        "overlap_recall": speaker["overlap_recall"], "overlap_precision": speaker["overlap_precision"],
        "enrollment_overlap_fraction": summary["enrollment"]["overlap_fraction"],
        **{f"{field}_p95": times.get(field, {}).get("p95") for field in TIME_METRICS},
    }
    if "identity" in summary:
        identity = summary["identity"]
        metrics.update({field: identity[field] for field in (
            "candidate_count", "candidate_precision",
            "known_profile_coverage", "unknown_profile_coverage",
            "known_candidate_accuracy", "known_rejection_rate", "known_misidentification_rate",
            "unknown_rejection_rate", "unknown_misidentification_rate",
        )})
    if "enrollment_trials" in summary:
        trials = summary["enrollment_trials"]
        metrics.update({f"enrollment_{field}": trials[field] for field in (
            "usable_rate", "mixed_rate", "multiple_speakers_rate", "wrong_speaker_rate",
        )})
    if "voice_match_probes" in summary:
        metrics.update({f"voice_match_probe_{field}": summary["voice_match_probes"][field]
                        for field in ("total", *VOICE_PROBE_OUTCOMES)})
    if "long_gap_identity" in summary:
        metrics.update({f"long_gap_identity_{field}": summary["long_gap_identity"][field]
                        for field in ("pairs", "both_correct", "with_misidentification")})
    require(all(value is None or type(value) is int or type(value) is float and isfinite(value) for value in metrics.values()),
            Issue.INVALID_BASELINE_METRIC)
    return metrics


def confirmation_turns(row, turns):
    """Identify a confirmation by its uniquely dominant reference turn, not the ASR row number."""
    indexed = defaultdict(list)
    for trial in row.get("enrollment_trials", []):
        confirmation = trial["confirmation"]
        overlaps = [(min(turn["end_ms"], confirmation["end_ms"]) - max(turn["start_ms"], confirmation["start_ms"]), i)
                    for i, turn in enumerate(turns, 1) if turn["speaker"] == trial["speaker"]]
        duration = confirmation["end_ms"] - confirmation["start_ms"]
        candidates = [i for ms, i in overlaps if ms * 2 > duration]
        if len(candidates) == 1:
            indexed[candidates[0]].append(trial)
    return {i: values[0] for i, values in indexed.items() if len(values) == 1}


def device_group_metrics(rows, trials, with_voice):
    # All attempted registrations stay in the main report. Only compare trials
    # bound to the same annotated utterance on both sides here.
    summary = summarize(rows, with_voice)
    summary["enrollment_trials"] = summarize_enrollment_trials(trials)
    metrics = comparison_metrics(summary)
    # This field includes unrelated registrations for the entire recording.
    del metrics["enrollment_overlap_fraction"]
    return metrics


def compare_device_pairs(pairs, cases, rows, turns, with_voice):
    model, enrollment_model, gallery = None, None, None
    indexed = {}
    for key, row in rows.items():
        if row["status"] == "failed":
            require(row["failure_code"] == "recorder.no_speech", Issue.PAIR_ANALYSIS_FAILED, case=key)
        else:
            require(row["model"] and (model is None or row["model"] == model), Issue.PAIR_MODEL_MISMATCH)
            model = row["model"]
        if row.get("voice_gallery_sha256") is not None:
            require(gallery is None or gallery == row["voice_gallery_sha256"], Issue.PAIR_GALLERY_MISMATCH)
            gallery = row["voice_gallery_sha256"]
        for trial in row.get("enrollment_trials", []):
            if trial["status"] == "registered":
                require(enrollment_model is None or enrollment_model == trial["model"], Issue.PAIR_ENROLLMENT_MISMATCH)
                enrollment_model = trial["model"]
        indexed[key] = confirmation_turns(row, turns[key])

    groups = defaultdict(list)
    details = {}
    for pair in pairs:
        name, left, right = pair["id"], pair["left"], pair["right"]
        conditions = tuple((cases[k]["device"], cases[k]["distance_cm"]) for k in (left, right))
        groups[conditions].append(pair)
        matched = sorted(indexed[left].keys() & indexed[right].keys())
        utterances = []
        for i, (x, y) in enumerate(zip(turns[left], turns[right], strict=True), 1):
            utterances.append({"index": i, "left": x, "right": y,
                               "delta_character_errors": y["character_errors"] - x["character_errors"],
                               "delta_matched_speaker_ms": y["matched_speaker_ms"] - x["matched_speaker_ms"]})
        details[name] = {"left": left, "right": right, "utterances": utterances,
                         "paired_confirmation_turns": matched,
                         "unpaired_trials": {side: len(rows[pair[side]].get("enrollment_trials", [])) - len(matched)
                                             for side in ("left", "right")}}

    comparisons = []
    for conditions, group in groups.items():
        output = {"pair_ids": [pair["id"] for pair in group]}
        changes = [turn["delta_character_errors"] for pair in group for turn in details[pair["id"]]["utterances"]]
        output["utterances"] = {"total": len(changes), "left_fewer_errors": sum(n > 0 for n in changes),
                                "right_fewer_errors": sum(n < 0 for n in changes), "tied": changes.count(0)}
        for side, (device, distance) in zip(("left", "right"), conditions):
            samples = [rows[pair[side]] for pair in group]
            trials = []
            for pair in group:
                key = pair[side]
                trials.extend(indexed[key][i] for i in details[pair["id"]]["paired_confirmation_turns"])
            output[side] = {"device": device, "distance_cm": distance, "paired_trials": len(trials),
                            "unpaired_trials": sum(details[p["id"]]["unpaired_trials"][side] for p in group),
                            "metrics": device_group_metrics(samples, trials, with_voice)}
        before, after = output["left"]["metrics"], output["right"]["metrics"]
        output["delta_right_minus_left"] = {
            k: after[k] - before[k] if before.get(k) is not None and after.get(k) is not None else None
            for k in sorted(before.keys() | after.keys())
        }
        comparisons.append(output)
    return {"pairs": details, "groups": comparisons}


def compare_summary(previous, current):
    before, after = comparison_metrics(previous), comparison_metrics(current)
    require(before.keys() == after.keys(), Issue.BASELINE_METRICS_MISMATCH)
    differences = {key: {"before": before[key], "after": value,
                        "delta": value - before[key] if value is not None and before[key] is not None else None}
                   for key, value in after.items()}
    if "identity" in current:
        differences["unresolved_reasons"] = {}
        for group in ("known", "unknown"):
            prior = previous["identity"]["unresolved_reasons"][group]
            latest = current["identity"]["unresolved_reasons"][group]
            require(isinstance(prior, dict) and all(type(count) is int and count > 0 for count in prior.values()),
                    Issue.INVALID_UNRESOLVED_COUNTS)
            differences["unresolved_reasons"][group] = {
                reason: {"before": prior.get(reason, 0), "after": latest.get(reason, 0),
                         "delta": latest.get(reason, 0) - prior.get(reason, 0)}
                for reason in sorted(prior.keys() | latest.keys())
            }
    return differences


def compare_group(previous, current):
    require(previous.keys() == current.keys(), Issue.BASELINE_GROUPS_MISMATCH)
    return {key: compare_summary(previous[key], summary) for key, summary in current.items()}


def enrollment_trial_inputs(sample, case_id):
    issue = Issue.INVALID_TRIAL_CONFIRMATION
    trials = sample.get("enrollment_trials", [])
    require(isinstance(trials, list), issue, case=case_id)
    if not trials:
        return Counter()
    duration = sample["time"].get("audio_ms")
    require(type(duration) is int and duration > 0, issue, case=case_id)
    inputs = Counter()
    for trial in trials:
        require(isinstance(trial, dict) and identifier(trial.get("speaker")), issue, case=case_id)
        confirmation = trial.get("confirmation")
        require(isinstance(confirmation, dict) and interval(confirmation.get("start_ms"), confirmation.get("end_ms"), duration),
                issue, case=case_id)
        inputs[trial["speaker"], confirmation["start_ms"], confirmation["end_ms"]] += 1
    return inputs


def valid_enrollment_reference(reference, speaker, duration):
    if not isinstance(reference, dict) or not interval(reference.get("start_ms"), reference.get("end_ms"), duration):
        return False
    outcome, label = reference.get("outcome"), reference.get("reference_speaker")
    if outcome == "same":
        return label == speaker
    if outcome == "different":
        return identifier(label) and label != speaker
    return outcome in ("mixed", "multiple_speakers", "insufficient_reference") and label is None


def require_baseline_enrollment_evidence(report):
    issue = Issue.BASELINE_ENROLLMENT_MISMATCH
    parameters = report.get("voice_profile_parameters")
    require(isinstance(parameters, dict), issue)
    expected_model = {field: parameters.get(field) for field in VOICE_PROFILE_PARAMETERS[:2]}
    expected_model["quality_revision"] = report.get("identity_gallery_quality_version")
    require(all(isinstance(value, str) and value.strip() for value in expected_model.values()), issue)
    trials, verified = [], set()
    for case_id, case in report["cases"].items():
        if not enrollment_trial_inputs(case, case_id):
            continue
        duration = case["time"]["audio_ms"]
        for trial in case["enrollment_trials"]:
            speaker, status = trial["speaker"], trial.get("status")
            confirmation, sample = trial["confirmation"], trial.get("sample")
            require(valid_enrollment_reference(confirmation, speaker, duration), issue)
            if status == "registered":
                require(valid_enrollment_reference(sample, speaker, duration), issue)
                start, end = sample["start_ms"], sample["end_ms"]
                disjoint = end <= confirmation["start_ms"] or confirmation["end_ms"] <= start
                require(sample.get("disjoint_from_confirmation") is disjoint, issue)
                if case_id in report["enrollment_cases"] and usable_enrollment_trial(trial) and trial.get("model") == expected_model:
                    verified.add((case_id, speaker, start, end))
            else:
                require(status in ENROLLMENT_FAILURE_STATUSES and sample is None, issue)
            trials.append(trial)
    require(all((pair["enrollment_case"], alias, pair["enrollment_start_ms"], pair["enrollment_end_ms"]) in verified
                for alias, pairs in report["cross_day_identity"].items() for pair in pairs.values()), issue)
    require(report["total"].get("enrollment_trials") == summarize_enrollment_trials(trials),
            Issue.BASELINE_SELECTION_MISMATCH)


def identity_probe_outcomes(sample, case_id):
    outcomes = defaultdict(Counter)
    if "identity" not in sample:
        return outcomes
    issue = Issue.INVALID_IDENTITY_DETAILS
    probes = sample.get("voice_match_probes")
    duration = sample["time"].get("audio_ms")
    require(type(duration) is int and duration > 0 and isinstance(probes, list)
            and all(isinstance(probe, dict) for probe in probes), issue, case=case_id)
    observed = Counter()
    for probe in probes:
        if "identity_outcome" not in probe:
            continue
        speaker, outcome = probe.get("reference_speaker"), probe["identity_outcome"]
        start, end = probe.get("start_ms"), probe.get("end_ms")
        require(identifier(speaker) and interval(start, end, duration) and outcome in VOICE_IDENTITY_OUTCOMES,
                issue, case=case_id)
        outcomes[speaker, start, end][outcome] += 1
        observed[outcome] += 1
    for outcome in VOICE_IDENTITY_OUTCOMES:
        known = sample["identity"].get(f"known_{outcome}", 0)
        unknown = sample["identity"].get(f"unknown_{outcome}", 0)
        require(type(known) is int and known >= 0 and type(unknown) is int and unknown >= 0
                and observed[outcome] == known + unknown, issue, case=case_id)
    return outcomes


def compare_identity_probes(previous, current):
    result = {"shared_intervals": 0, "changed_shared_intervals": 0,
              "baseline_only_intervals": 0, "current_only_intervals": 0, "cases": {}}
    for case_id, sample in current.items():
        baseline_sample = previous[case_id]
        require(("identity" in baseline_sample) == ("identity" in sample),
                Issue.IDENTITY_SCOPE_MISMATCH, case=case_id)
        before = identity_probe_outcomes(baseline_sample, case_id)
        after = identity_probe_outcomes(sample, case_id)
        result["shared_intervals"] += len(before.keys() & after.keys())
        result["baseline_only_intervals"] += len(before.keys() - after.keys())
        result["current_only_intervals"] += len(after.keys() - before.keys())
        changes = []
        for speaker, start, end in sorted(before.keys() | after.keys()):
            key = (speaker, start, end)
            if before.get(key) == after.get(key):
                continue
            result["changed_shared_intervals"] += int(key in before and key in after)
            changes.append({"reference_speaker": speaker, "start_ms": start, "end_ms": end,
                            "before": dict(sorted(before.get(key, {}).items())),
                            "after": dict(sorted(after.get(key, {}).items()))})
        if changes:
            result["cases"][case_id] = changes
    return result


def valid_cross_day_pair(later, pair, cases):
    if later not in cases or not isinstance(pair, dict):
        return False
    earlier = pair.get("enrollment_case")
    return (isinstance(earlier, str) and earlier in cases and earlier != later
            and interval(pair.get("enrollment_start_ms"), pair.get("enrollment_end_ms"), cases[earlier]["time"]["audio_ms"])
            and interval(pair.get("probe_start_ms"), pair.get("probe_end_ms"), cases[later]["time"]["audio_ms"]))


def baseline_calibrated_conditions(evidence):
    rows = evidence.get("device_distances")
    issue = Issue.MISSING_CALIBRATED_CONDITIONS
    require(isinstance(rows, list) and rows, issue)
    require(all(isinstance(row, dict) and row.keys() == {"device", "distance_cm"}
                and isinstance(row["device"], str) and row["device"].strip()
                and type(row["distance_cm"]) is int and row["distance_cm"] > 0 for row in rows), issue)
    conditions = {(row["device"], row["distance_cm"]) for row in rows}
    require(len(rows) == len(conditions), issue)
    return conditions


def valid_long_gap_pair(pair, windows):
    if not isinstance(pair, dict):
        return False
    probes, boundary = pair.get("probes"), pair.get("unshared_boundary")
    if not isinstance(probes, list) or len(probes) != 2 or not all(isinstance(probe, dict) for probe in probes):
        return False
    if not isinstance(boundary, dict):
        return False
    alias, speakers = pair.get("speaker"), boundary.get("shared_reference_speakers")
    if not identifier(alias) or not isinstance(speakers, list) or not all(identifier(item) for item in speakers) or alias in speakers:
        return False
    first, last = probes
    left, cut, right = first.get("window"), boundary.get("after_window"), last.get("window")
    if not all(type(index) is int for index in (left, cut, right)) or not 0 <= left <= cut < right < len(windows):
        return False
    overlap = boundary.get("input_overlap_ms")
    if (not isinstance(overlap, list) or len(overlap) != 2 or not all(type(value) is int for value in overlap)
            or overlap != [windows[cut + 1][2], windows[cut][3]] or (overlap[0] == overlap[1] and speakers)):
        return False
    for probe, index in zip(probes, (left, right)):
        start, end, input_start, input_end = windows[index]
        if (not interval(probe.get("start_ms"), probe.get("end_ms"), end) or probe["start_ms"] < start
                or not all(type(probe.get(key)) is int and probe[key] == expected
                           for key, expected in (("input_start_ms", input_start), ("input_end_ms", input_end)))):
            return False
    return True


def valid_long_gap_recording(sample):
    pairs = sample.get("long_gap_identity", [])
    if not isinstance(pairs, list):
        return False
    if not pairs:
        return True
    decisions = sample.get("voice_match_probes")
    timing = sample.get("time")
    duration = timing.get("audio_ms") if isinstance(timing, dict) else None
    if not isinstance(decisions, list) or type(duration) is not int or duration <= 0:
        return False
    try:
        windows = parse_analysis_windows(sample.get("window_bounds_ms"), duration)
    except ValueError:
        return False
    by_label = {}
    for decision in decisions:
        if not isinstance(decision, dict):
            return False
        label = decision.get("speaker_label")
        if not identifier(label) or label in by_label:
            return False
        by_label[label] = decision
    speakers = set()
    for pair in pairs:
        if not valid_long_gap_pair(pair, windows) or pair["speaker"] in speakers:
            return False
        speakers.add(pair["speaker"])
        first, last = pair["probes"]
        if first.get("speaker_label") == last.get("speaker_label"):
            return False
        for probe in pair["probes"]:
            label = probe.get("speaker_label")
            decision = by_label.get(label) if identifier(label) else None
            if (decision is None or not interval(probe.get("start_ms"), probe.get("end_ms"), duration)
                    or probe.get("reference_speaker") != pair["speaker"]
                    or probe.get("identity_outcome") not in VOICE_IDENTITY_OUTCOMES
                    or not all(probe.get(key) == decision.get(key) for key in ("reference_speaker", "identity_outcome", "start_ms", "end_ms"))):
                return False
        if (first["end_ms"] > last["start_ms"] or type(pair.get("gap_ms")) is not int
                or pair["gap_ms"] != last["start_ms"] - first["end_ms"]):
            return False
    return True


def compare_reports(path, current):
    baseline_bytes = path.read_bytes()
    previous = json.loads(baseline_bytes)
    require(isinstance(previous, dict) and type(previous.get("version")) is int and previous["version"] == current["version"]
            and previous.get("corpus_sha256") == current["corpus_sha256"], Issue.BASELINE_CORPUS_MISMATCH)
    scope = current.get("scope")
    require(scope in ("diagnostic", "evaluation", "acceptance") and previous.get("scope") == scope,
            Issue.BASELINE_SCOPE_MISMATCH)
    acceptance = scope == "acceptance"
    if acceptance:
        require(previous.get("scope") == "acceptance" and previous.get("corpus_coverage") == current["corpus_coverage"],
                Issue.BASELINE_COVERAGE_MISMATCH)
        require(previous.get("long_session_capture") and previous["long_session_capture"] == current["long_session_capture"],
                Issue.BASELINE_CAPTURE_MISMATCH)
        evidence = previous.get("voice_calibration")
        require(isinstance(evidence, dict) and valid_sha256(evidence.get("evaluation_id")) and valid_sha256(evidence.get("report_sha256"))
                and previous.get("voice_profile") == "campp-" + evidence["evaluation_id"][:24],
                Issue.MISSING_BASELINE_CALIBRATION)
        require(previous.get("enrollment_cases") == current["enrollment_cases"],
                Issue.BASELINE_ENROLLMENT_CASES_MISMATCH)
        baseline_gallery = previous.get("identity_gallery_sha256")
        current_gallery = current.get("identity_gallery_sha256")
        require(valid_sha256(baseline_gallery) and evidence.get("enrollment_gallery_sha256") == baseline_gallery,
                Issue.BASELINE_GALLERY_MISMATCH)
        gallery_sources = previous.get("identity_gallery_sources_sha256")
        require(valid_sha256(current_gallery) and valid_sha256(gallery_sources)
                and gallery_sources == current.get("identity_gallery_sources_sha256"),
                Issue.BASELINE_SOURCES_MISMATCH)
        previous_cross_day = previous.get("cross_day_identity")
        require(isinstance(previous_cross_day, dict) and len(previous_cross_day) >= CROSS_DAY_CONTACTS_REQUIRED
                and all(identifier(alias) and isinstance(sources, dict) and sources
                        and all(valid_cross_day_pair(later, pair, current["cases"]) for later, pair in sources.items())
                        for alias, sources in previous_cross_day.items()),
                Issue.MISSING_BASELINE_CROSS_DAY)
        prior_cases = previous.get("cases")
        require(isinstance(prior_cases, dict) and prior_cases and previous.get("verified_audio_sources") and
                all(isinstance(sample, dict) and isinstance(sample.get("audio_evidence"), dict)
                    and sample["audio_evidence"].get("source") in ("file", "microphone") for sample in prior_cases.values()),
                Issue.MISSING_BASELINE_AUDIO)
        require(all(sample.get("upload_time_source") == "recorder_first_chunk"
                    and type(sample["audio_evidence"].get("first_chunk_received_at")) is int
                    and sample["audio_evidence"]["first_chunk_received_at"] > 0 for sample in prior_cases.values()),
                Issue.MISSING_BASELINE_UPLOAD_TIME)
        counts = [sample.get("verified_match_selections") for sample in prior_cases.values()]
        require(all(type(count) is int and count >= 0 for count in counts) and any(counts),
                Issue.MISSING_BASELINE_SELECTIONS)
        total = previous.get("total")
        long_gap = total.get("long_gap_identity") if isinstance(total, dict) else None
        issue = Issue.INVALID_BASELINE_LONG_GAP
        require(all(valid_long_gap_recording(sample) for sample in prior_cases.values()), issue)
        counts = summarize_long_gap_identity([pair for sample in prior_cases.values() for pair in sample.get("long_gap_identity", [])])
        require(isinstance(long_gap, dict) and counts["both_correct"] > 0
                and all(type(long_gap.get(key)) is int and long_gap[key] == value for key, value in counts.items()), issue)
        require(has_verified_long_gap(prior_cases, previous["long_session_capture"]),
                Issue.BASELINE_LONG_GAP_MISMATCH)
        require_baseline_enrollment_evidence(previous)
        conditions = require_product_identity_limits(prior_cases, evidence.get("limits"))
        require_product_pickup_coverage(conditions, baseline_calibrated_conditions(evidence))
    require("voice_enrolled_speakers_sha256" in previous
            and previous["voice_enrolled_speakers_sha256"] == current["voice_enrolled_speakers_sha256"],
            Issue.BASELINE_CONTACTS_MISMATCH)
    try:
        baseline_cases = previous["cases"]
        require(baseline_cases.keys() == current["cases"].keys(), Issue.BASELINE_CASES_MISMATCH)
        if acceptance:
            require(all(sample.get("identity_people") == current["cases"][key].get("identity_people")
                        for key, sample in baseline_cases.items()), Issue.BASELINE_ROSTER_MISMATCH)
            require(all(sample.get("identity_condition") == current["cases"][key].get("identity_condition")
                        for key, sample in baseline_cases.items()), Issue.BASELINE_CONDITIONS_MISMATCH)
        baseline_bindings = [sample.get("recording_binding_sha256") for sample in baseline_cases.values()]
        require(all(valid_sha256(binding) for binding in baseline_bindings)
                and len(set(baseline_bindings)) == len(baseline_cases), Issue.INVALID_BASELINE_BINDINGS)
        baseline_bindings = set(baseline_bindings)
        for key, sample in current["cases"].items():
            require(sample["recording_binding_sha256"] not in baseline_bindings,
                    Issue.REUSED_BASELINE_RECORDING, case=key)
            prior_sample = baseline_cases[key]
            wav_digest = prior_sample.get("normalized_wav_sha256")
            require(valid_sha256(wav_digest) and sample.get("normalized_wav_sha256") == wav_digest,
                    Issue.BASELINE_WAV_MISMATCH, case=key)
            before = enrollment_trial_inputs(prior_sample, key)
            after = enrollment_trial_inputs(sample, key)
            require(before == after, Issue.BASELINE_TRIAL_MISMATCH, case=key)
        differences = {"baseline_report_sha256": hashlib.sha256(baseline_bytes).hexdigest(),
                       "baseline_voice_profile": previous["voice_profile"]}
        if current["voice_profile"]:
            prior_parameters = previous.get("voice_profile_parameters")
            require(isinstance(prior_parameters, dict) and prior_parameters.keys() == set(VOICE_PROFILE_PARAMETERS),
                    Issue.MISSING_BASELINE_PROFILE)
            prior_model = validate_voice_profile_parameters(prior_parameters)[:2]
            differences["baseline_voice_profile_parameters"] = prior_parameters
            if acceptance:
                current_model = validate_voice_profile_parameters(current["voice_profile_parameters"])[:2]
                prior_quality = previous.get("identity_gallery_quality_version")
                current_quality = current.get("identity_gallery_quality_version")
                require(all(isinstance(quality, str) and quality.strip() for quality in (prior_quality, current_quality)),
                        Issue.MISSING_QUALITY_VERSION)
                same_extractor = prior_model == current_model and prior_quality == current_quality
                require(not same_extractor or baseline_gallery == current_gallery,
                        Issue.BASELINE_EMBEDDINGS_MISMATCH)
                differences["baseline_identity_gallery_sha256"] = baseline_gallery
                differences["embedding_gallery_changed"] = baseline_gallery != current_gallery
            for key, sample in current["cases"].items():
                baseline_sample = baseline_cases[key]
                field = "voice_gallery_sha256"
                issue = Issue.BASELINE_MATCH_GALLERY_MISMATCH
                require(field in baseline_sample and field in sample, issue, case=key)
                prior_digest, current_digest = baseline_sample[field], sample[field]
                if acceptance:
                    require(prior_digest in (None, baseline_gallery) and current_digest in (None, current_gallery),
                            issue, case=key)
                else:
                    require(prior_digest == current_digest, issue, case=key)
            differences["identity_probe_changes"] = compare_identity_probes(baseline_cases, current["cases"])
        differences["total"] = compare_summary(previous["total"], current["total"])
        for group in ("by_scenario", "by_distance_cm", "by_device"):
            differences[group] = compare_group(previous[group], current[group])
        previous_distances = previous["by_device_distance"]
        current_distances = current["by_device_distance"]
        require(previous_distances.keys() == current_distances.keys(), Issue.BASELINE_DEVICES_MISMATCH)
        differences["by_device_distance"] = {device: compare_group(previous_distances[device], distances)
                                             for device, distances in current_distances.items()}
        return differences
    except (AttributeError, KeyError, TypeError):
        raise EvaluationError(Issue.MISSING_BASELINE_FIELDS) from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path, help="compare with a previous report for the same corpus manifest")
    parser.add_argument("--device-pairs", type=Path,
                        help="compare synchronized turns across devices or distances and verify audio and upload receipts")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--diagnostic", action="store_true",
                       help="evaluate transcription, diarization and enrollment samples on a documented public corpus")
    scope.add_argument("--acceptance", action="store_true",
                       help="check scenario coverage, timing and calibrated identity decisions")
    scope.add_argument("--prepare-corpus", action="store_true",
                       help="fill in recording digests, durations and dates from saved recordings")
    parser.add_argument("--calibration-report", type=Path, help="voice calibration report required for acceptance")
    parser.add_argument("--verify-audio", action="store_true",
                        help="verify normalized WAV files, originals and save receipts on disk")
    args = parser.parse_args()
    if args.prepare_corpus and (args.baseline or args.calibration_report or args.device_pairs):
        parser.error("--prepare-corpus cannot be combined with --device-pairs, --baseline or --calibration-report")
    try:
        if args.prepare_corpus:
            output = prepare_corpus(LOCAL_DSN_FILE, args.corpus, args.run)
        else:
            output = evaluate(LOCAL_DSN_FILE, args.corpus, args.run, diagnostic=args.diagnostic, acceptance=args.acceptance,
                              verify_audio=args.verify_audio, calibration_report=args.calibration_report,
                              device_pairs=args.device_pairs)
            if args.baseline:
                output["comparison"] = compare_reports(args.baseline, output)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Evaluation failed: {error}\n")
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
