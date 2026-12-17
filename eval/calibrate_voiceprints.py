"""Build and independently evaluate a local Recorder voice-match profile."""

import argparse
import hashlib
import heapq
import http.client
import io
import json
import os
import re
import struct
import tempfile
import time
import uuid
import wave
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from datetime import date
from math import ceil
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

from capture_dates import check_recording_date, parse_time_zone
from evaluate_recordings import (ACCEPTANCE_SCENARIOS, CALIBRATION_PROBE_SOURCE, CALIBRATION_REPORT_VERSION,
                                 CALIBRATION_VECTOR_SOURCE, load_annotated_corpus, reference_voice,
                                 require_product_pickup_coverage, require_product_pickup_endpoints, require_scenarios,
                                 selected_match_interval, selection_digest, valid_sha256, voice_gallery_fingerprint)
from recorder_evidence import CURRENT_VOICE_MATCH_RECEIPT, LOCAL_DSN_FILE, audio_root, read_snapshot
from recorder_voice_vault import (VOICEPRINT_ENCODING, VOICEPRINT_VECTOR_BYTES, VoiceprintVault,
                                  external_voiceprint_key, read_voiceprint_key)
from server import inference_token_from_environment
from speaker_overlap import OVERLAP_UNAVAILABLE, voice_context
from voice_match import (CROSS_DAY_CONTACTS_REQUIRED, MAX_MATCH_REFERENCES, RATE_LIMITS, VOICE_QUALITY_REJECTIONS,
                         candidate_rates_pass, cosine_scores, passes_score_limits as passes, unit_vector)
from voiceprint import MAX_SAMPLE_SECONDS, MIN_SAMPLE_MS, MIN_VOICED_MS


SPLITS = ("enrollment", "calibration", "validation")
CASE_FIELDS = {"id", "speaker", "session", "distance_cm", "environment", "device", "split"}
IDENTIFIER = re.compile(r"[a-zA-Z0-9_-]{1,80}")
RECORD_ID = re.compile(r"rec_[a-f0-9]{32}")
RATE = 16000
MAX_CLIPS = 4  # One batch, also used for fixed short-clip experiments.
MAX_VOICE_PROBES = 2 * MAX_CLIPS
VOICE_SELECTION_REVISION = "capture-span-v1+selection-v13-"  # Recorder media-boundary configuration.


@dataclass(frozen=True)
class RuntimeSource:
    recording_id: str
    segment_id: str
    enrollment_id: str | None = None


@dataclass(frozen=True)
class EnrollmentEvidence:
    execution_id: str
    contact_id: str
    selected: tuple[int, int] | None = None
    embedding_id: str | None = None
    version: tuple[str, str, str] | None = None
    tenant_id: str | None = None
    sealed_vector: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class MatchEvidence:
    execution_id: str
    selected: tuple[int, int]
    gallery_sha256: str
    selection_sha256: str
    model: tuple[str, str]


@dataclass(frozen=True)
class Case:
    speaker: str
    session: str
    capture_day: int
    distance_cm: int | None
    split: str
    clips: tuple[Path, ...] = ()
    recording: Path | None = None
    probes: tuple[tuple[int, int], ...] = ()
    runtime: RuntimeSource | None = None
    wav_sha256: bytes | None = None
    enrollment_evidence: EnrollmentEvidence | None = None
    capture_cuts: tuple[int, ...] = ()
    device: str = ""
    environment: str = ""
    time_zone: ZoneInfo | None = None
    runtime_recorded_at_ms: int | None = None
    runtime_clustering: str = ""
    consent_ref: str | None = None
    reference_segments: tuple[dict, ...] | None = None
    match_evidence: MatchEvidence | None = None


@dataclass(frozen=True)
class ProbeAudio:
    wav: bytes
    sample_digest: bytes
    bounds: tuple[int, int] | None = None
    context_digest: bytes | None = None
    source_interval: tuple[int, int] | None = None


@dataclass(frozen=True)
class ReferenceCorpus:
    by_source_sha256: dict
    sha256: str


@dataclass(frozen=True)
class Trial:
    known: bool
    leader_is_correct: bool
    score: float | None
    gap: float | None
    distance_cm: int | None
    days_since_latest_enrollment: int | None = None
    device: str = ""
    environment: str = ""
    session: str = ""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(path, diagnostic, *, plan=False):
    raw = path.read_bytes()
    data = json.loads(raw)
    require(isinstance(data, dict) and set(data) <= {"version", "cases", "limits", "time_zone"}
            and type(data.get("version")) is int and data["version"] == 1,
            "清单版本或字段无效。")
    time_zone = None if diagnostic else parse_time_zone(data.get("time_zone", "UTC"))
    root = path.resolve().parent
    rows = data.get("cases")
    require(isinstance(rows, list) and rows, "清单没有录音样本。")
    cases, identifiers, sessions, speaker_days = [], set(), {}, {}
    diagnostic_fields = rows[0] if diagnostic and isinstance(rows[0], dict) else {}
    day_field = "day_index" if "day_index" in diagnostic_fields else "date"
    provenance_field = "source_ref" if "source_ref" in diagnostic_fields else "consent_ref"
    required_fields = CASE_FIELDS | {day_field, provenance_field}
    for index, row in enumerate(rows, 1):
        require(isinstance(row, dict), f"第 {index} 条样本的字段无效。")
        if not diagnostic and set(row) & {"day_index", "source_ref"}:
            raise ValueError(f"第 {index} 条样本只适用于诊断。正式标定需要录制日期、实测距离和授权凭据编号。")
        isolated = set(row) == required_fields | {"clips"}
        manual = set(row) == required_fields | {"recording", "probes"}
        from_runtime = set(row) == required_fields | {"recording", "runtime"}
        if plan:
            require(CASE_FIELDS | {"date"} <= row.keys() <= required_fields | {"recording", "runtime"},
                    f"第 {index} 条计划样本的字段无效。")
        else:
            require(isolated or manual or from_runtime, f"第 {index} 条样本的字段无效。")
            require(diagnostic or from_runtime, "正式标定须提供原录音和 Recorder 自动选段的回执编号。")
        number_fields = ["id", "speaker", "session"]
        if not plan or provenance_field in row:
            number_fields.append(provenance_field)
        for key in number_fields:
            require(isinstance(row[key], str) and IDENTIFIER.fullmatch(row[key]), f"第 {index} 条样本的 {key} 缺少有效编号。")
        require(row["id"] not in identifiers, f"第 {index} 条样本编号重复。")
        identifiers.add(row["id"])
        require(all(isinstance(row[key], str) and row[key].strip() for key in ("environment", "device")),
                f"第 {index} 条样本缺少环境或设备。")
        if day_field == "day_index":
            capture_day = row[day_field]
            require(type(capture_day) is int and capture_day >= 0, f"第 {index} 条样本的相对记录日无效。")
        else:
            require(isinstance(row[day_field], str), f"第 {index} 条样本缺少录制日期。")
            capture_day = date.fromisoformat(row[day_field]).toordinal()
        distance = row["distance_cm"]
        split = row["split"]
        require(split in SPLITS and ((type(distance) is int and distance > 0) or (diagnostic and distance is None)),
                f"第 {index} 条样本的分组或距离无效。")
        if not diagnostic:
            for registry, key, value in (
                (sessions, row["session"], (split, capture_day)),
                (speaker_days, (row["speaker"], capture_day), split),
            ):
                require(registry.setdefault(key, value) == value, "同一次录音或同一人的同一天录音跨组使用。")
        case = dict(speaker=row["speaker"], session=row["session"], capture_day=capture_day, distance_cm=distance,
                    split=split, device=row["device"].strip(), environment=row["environment"].strip(), time_zone=time_zone,
                    consent_ref=row.get("consent_ref"))
        if plan:
            recording = local_audio_path(root, row["recording"]) if "recording" in row else None
            source = runtime_source(row["runtime"], split == "enrollment") if "runtime" in row else None
            cases.append(Case(**case, recording=recording, runtime=source))
        elif isolated:
            require(isinstance(row["clips"], list) and 1 <= len(row["clips"]) <= MAX_CLIPS,
                    f"第 {index} 条样本需包含 1 至 {MAX_CLIPS} 个候选片段。")
            clips = tuple(local_audio_path(root, clip) for clip in row["clips"])
            cases.append(Case(**case, clips=clips))
        elif manual:
            recording = local_audio_path(root, row["recording"])
            ranges = probe_intervals(row["probes"])
            cases.append(Case(**case, recording=recording, probes=ranges))
        else:
            recording = local_audio_path(root, row["recording"])
            source = runtime_source(row["runtime"], split == "enrollment")
            cases.append(Case(**case, recording=recording, runtime=source))
    if diagnostic or (plan and "limits" not in data):
        return cases, None, raw
    limits = data.get("limits")
    require(isinstance(limits, dict) and set(limits) == {*RATE_LIMITS, "min_cases_per_group"},
            "请填写全部验收指标和每组最少样本数量。")
    require(type(limits["min_cases_per_group"]) is int and limits["min_cases_per_group"] > 0,
            "每组最少样本数量必须是正整数。")
    require(all(type(limits[key]) in (int, float) and 0 <= limits[key] <= 1 for key in RATE_LIMITS),
            "验收比例必须介于 0 和 1 之间。")
    require(limits["min_correct_candidate_rate"] > 0 and limits["min_unknown_rejection_rate"] > 0,
            "已登记命中率和未知人员拒识率的下限必须大于 0。")
    return cases, limits, raw


def local_audio_path(root, name):
    require(isinstance(name, str) and name, "录音文件路径无效。")
    path = (root / name).resolve()
    require(path.is_relative_to(root), "录音文件须位于清单目录内。")
    return path


def probe_interval(probe):
    bounds = {"start_ms", "end_ms"}
    require(isinstance(probe, dict) and bounds <= set(probe) <= bounds | {"segment_id"}, "候选区间须包含起止时间。")
    start, end = probe["start_ms"], probe["end_ms"]
    require(type(start) is int and type(end) is int and start >= 0 and MIN_SAMPLE_MS <= end - start <= MAX_SAMPLE_SECONDS * 1000,
            "候选区间须介于 2.2 秒和 12 秒之间。")
    return start, end


def probe_intervals(probes, limit=MAX_VOICE_PROBES):
    require(isinstance(probes, list) and len(probes) <= limit, "候选区间数无效。")
    return tuple(probe_interval(probe) for probe in probes)


def runtime_source(data, enrollment):
    fields = {"recording_id", "segment_id"} | ({"enrollment_id"} if enrollment else set())
    require(isinstance(data, dict) and data.keys() == fields
            and all(isinstance(value, str) and RECORD_ID.fullmatch(value) for value in data.values()),
            "标定样本的 Recorder 录音、发言或登记编号无效。")
    return RuntimeSource(**data)


def reference_segments_for(case, source, references):
    if references is None:
        return None
    reference = references.by_source_sha256.get(source["source_sha256"])
    require(reference is not None, f"{case.session} 的原文件指纹不在人工参考清单中。")
    require(reference["duration_ms"] == source["duration_ms"]
            and date.fromisoformat(reference["recorded_on"]).toordinal() == case.capture_day
            and reference["distance_cm"] == case.distance_cm and reference["device"].strip() == case.device
            and reference["environment"].strip() == case.environment,
            f"{case.session} 的时长、日期、实测距离、设备或环境与人工参考清单不一致。")
    require(case.consent_ref and reference["participants"].get(case.speaker) == case.consent_ref,
            f"{case.session} 的匿名说话人或授权凭据与人工参考清单不一致。")
    segments = tuple(reference["segments"])
    require(any(segment["speaker"] == case.speaker for segment in segments),
            f"{case.session} 的人工参考没有这位说话人的发言。")
    return segments


def resolve_runtime_cases(groups, dsn_file, references=None):
    resolved = {split: [] for split in SPLITS}
    account = None
    clustering = None
    contacts_by_alias, aliases_by_contact = {}, {}
    wav_splits, probe_recordings = {}, set()
    with read_snapshot(dsn_file) as db:
        for split, cases in groups.items():
            for case in cases:
                if case.runtime is None:
                    resolved[split].append(case)
                    continue
                source = read_runtime_recording(db, case.runtime.recording_id)
                reference = reference_segments_for(case, source, references)
                owner = source["tenant_id"], source["owner_user_id"]
                require(account is None or account == owner, "同一轮声纹标定须使用同一个 Recorder 租户和账号。")
                account = owner
                recorded_at_ms = None
                if case.time_zone is not None:
                    recorded_at_ms = check_recording_date(date.fromordinal(case.capture_day), source["recorded_at"],
                                                          case.time_zone, case.session)
                source_clustering = source["speaker_clustering"]
                require(isinstance(source_clustering, str) and source_clustering.strip(), "来源录音缺少说话人分离配置。")
                require(clustering is None or clustering == source_clustering, "同一轮标定的说话人分离配置必须一致。")
                clustering = source_clustering
                wav_digest = bytes.fromhex(source["wav_sha256"])
                require(wav_splits.setdefault(wav_digest, split) == split, "同一份标准 WAV 不能跨组使用。")
                evidence = None
                match = None
                if split == "enrollment":
                    evidence = read_enrollment_evidence(db, case.runtime, source, stored_vector=references is not None)
                    contact = evidence.contact_id
                    require(contacts_by_alias.setdefault(case.speaker, contact) == contact
                            and aliases_by_contact.setdefault(contact, case.speaker) == case.speaker,
                            "登记组的匿名说话人须与 Recorder 联系人一一对应。")
                    probes = (evidence.selected,) if evidence.selected is not None else ()
                else:
                    trial = case.speaker, wav_digest
                    require(trial not in probe_recordings, "同一说话人的同一份标准 WAV 只能计为一次独立比对。")
                    probe_recordings.add(trial)
                    if references is None:
                        probes = read_match_probes(db, case.runtime, source)
                    else:
                        match = read_selected_match(db, case.runtime, source)
                        probes = (match.selected,) if match is not None else ()
                require(all(end <= source["duration_ms"] for _, end in probes), "回执中的候选区间超出了来源录音。")
                cuts = read_runtime_capture_cuts(source)
                selected = evidence.selected if evidence is not None else None
                if match is not None:
                    selected = match.selected
                if selected is not None:
                    require(probe_within_span(*selected, cuts), "完成回执的声纹片段跨越采集缺口。")
                resolved[split].append(replace(case, probes=probes, wav_sha256=wav_digest,
                                               enrollment_evidence=evidence, capture_cuts=cuts,
                                               runtime_recorded_at_ms=recorded_at_ms, runtime_clustering=source_clustering,
                                               reference_segments=reference, match_evidence=match))
    if references is not None:
        gallery = enrolled_gallery_fingerprint(case for case in resolved["enrollment"]
                                               if case.enrollment_evidence is not None and case.enrollment_evidence.embedding_id)
        for split in SPLITS[1:]:
            for case in resolved[split]:
                if case.match_evidence is not None:
                    require(case.match_evidence.gallery_sha256 == gallery,
                            f"{case.session} 实际比对的声纹库与标定登记组不一致。请固定声纹库后复跑。")
    return resolved


def read_runtime_recording(db, recording_id):
    source = db.execute("""
        SELECT r.tenant_id, r.owner_user_id, r.source, r.duration_ms, r.attempts, r.recorded_at, a.storage_key,
               a.wav_bytes, a.wav_sha256, a.source_sha256, t.speaker_clustering, max(o.finished_at) AS finished_at
        FROM recording r
        JOIN audio_asset a ON a.audio_asset_id = r.audio AND a.tenant_id = r.tenant_id
             AND a.owner_user_id = r.owner_user_id AND a.deleted = FALSE
        JOIN transcript t ON t.recording = r.recording_id AND t.tenant_id = r.tenant_id AND t.deleted = FALSE
        JOIN _operations o ON o.resource_id = r.recording_id AND o.tenant_id = r.tenant_id
             AND o.action_key = 'recording.analyze' AND o.owner = 'action' AND o.kind = 'action.execution'
             AND o.status = 'succeeded' AND o.finished_at >= r.analysis_updated_at
             AND (NULLIF(o.result_json, '')::jsonb #>> '{output,status}') = 'succeeded'
        WHERE r.recording_id = %s AND r.status = 'succeeded' AND r.deleted = FALSE
        GROUP BY r.id, a.id, t.id
    """, (recording_id,)).fetchone()
    require(source and isinstance(source["wav_sha256"], str) and re.fullmatch(r"[a-f0-9]{64}", source["wav_sha256"]),
            "标定录音缺少已完成的 Recorder 分析或 WAV 指纹。")
    return source


def read_runtime_capture_cuts(source):
    if source["source"] != "microphone":
        return ()
    key = source["storage_key"]
    require(isinstance(key, str) and re.fullmatch(r"[a-f0-9]{64}", key), "采集录音缺少有效存储编号。")
    root = audio_root()
    owner = hashlib.sha256("\0".join(("recorder-owner-v1", source["tenant_id"], source["owner_user_id"])).encode()).hexdigest()
    path = (root / owner / key / "capture.json").resolve()
    require(path.is_relative_to(root), "采集时间线不在 Recorder 音频目录内。")
    try:
        with path.open("rb") as handle:
            raw = handle.read((1 << 20) + 1)
    except OSError as exc:
        raise ValueError("无法读取 Recorder 采集时间线。") from exc
    require(len(raw) <= 1 << 20, "Recorder 采集时间线超出大小限制。")
    data = json.loads(raw)
    require(isinstance(data, dict), "Recorder 采集时间线无效。")
    complete, audio = data.get("complete"), data.get("audio")
    require(isinstance(complete, dict) and isinstance(audio, dict), "Recorder 采集时间线无效。")
    samples = complete.get("samples")
    require(type(samples) is int and samples > 0 and 44 + 2 * samples == source["wav_bytes"]
            and audio.get("storage_key") == key and audio.get("wav_sha256") == source["wav_sha256"],
            "Recorder 采集时间线与来源音频不一致。")
    timeline = complete.get("timeline")
    require(isinstance(timeline, dict), "Recorder 采集时间线无效。")
    gaps = timeline.get("gaps")
    if gaps is None:
        return ()
    require(isinstance(gaps, list) and len(gaps) <= 4096, "Recorder 采集缺口无效。")
    cuts = []
    for gap in gaps:
        require(isinstance(gap, dict) and type(gap.get("after_samples")) is int
                and (cuts[-1] if cuts else 0) <= gap["after_samples"] <= samples
                and type(gap.get("duration_ms")) is int and 1 <= gap["duration_ms"] <= 365 * 24 * 60 * 60 * 1000
                and gap.get("kind") in ("pause", "interruption"), "Recorder 采集缺口无效。")
        cuts.append(gap["after_samples"])
    return tuple(cuts)


def read_enrollment_evidence(db, binding, source, *, stored_vector=False):
    rows = db.execute("""
        SELECT e.status, e.contact, e.start_ms, e.end_ms, e.source_segment, e.speaker_model_id, e.speaker_model_revision,
               e.quality_revision, v.voiceprint_embedding_id, o.operation_id, v.vector_encoding,
               CASE WHEN %s THEN v.vector_f32le END AS sealed_vector,
               (NULLIF(o.result_json, '')::jsonb #>> '{output,probes}') AS probes
        FROM voiceprint_enrollment e
        JOIN contact c ON c.contact_id = e.contact AND c.tenant_id = e.tenant_id
             AND c.status = 'active' AND c.deleted = FALSE AND c.voice_authorized_at > 0
             AND c.voice_consent_epoch = e.consent_epoch
        JOIN speaker_assignment s ON s.speaker_assignment_id = e.assignment AND s.tenant_id = e.tenant_id
             AND s.recording = e.recording AND s.contact = e.contact AND s.revision = e.assignment_revision AND s.deleted = FALSE
        JOIN record_timer t ON t.tenant_id = e.tenant_id AND t.record_id = e.recording
             AND t.object_key = 'recording' AND t.target_key = 'recording.process_voiceprint'
             AND t.status = 'fired' AND t.deleted = FALSE
             AND (t.payload_json::jsonb ->> 'enrollment_id') = e.voiceprint_enrollment_id
             AND jsonb_typeof(t.payload_json::jsonb -> 'attempt') = 'number'
             AND (t.payload_json::jsonb ->> 'attempt') = e.attempts::text
             AND (t.payload_json::jsonb ->> 'confirmation_segment_id') = %s
        JOIN _operations o ON o.tenant_id = t.tenant_id AND o.resource_id = t.record_id
             AND o.action_key = t.target_key AND o.reference = t.record_timer_id
             AND o.owner = 'action' AND o.kind = 'action.execution' AND o.status = 'succeeded'
             AND o.finished_at >= %s
             AND (NULLIF(o.result_json, '')::jsonb #>> '{output,enrollment}') = e.voiceprint_enrollment_id
             AND (NULLIF(o.result_json, '')::jsonb #>> '{output,confirmation_segment_id}') = %s
             AND (NULLIF(o.result_json, '')::jsonb #>> '{output,status}') = e.status
        LEFT JOIN voiceprint_embedding v ON v.enrollment = e.voiceprint_enrollment_id AND v.tenant_id = e.tenant_id
             AND v.deleted = FALSE
        WHERE e.voiceprint_enrollment_id = %s AND e.recording = %s AND e.tenant_id = %s
            AND e.owner_user_id = %s AND e.status IN ('registered', 'rejected') AND e.deleted = FALSE
    """, (stored_vector, binding.segment_id, source["finished_at"], binding.segment_id, binding.enrollment_id,
          binding.recording_id, source["tenant_id"], source["owner_user_id"])).fetchall()
    require(len(rows) == 1 and isinstance(rows[0]["probes"], str), "声纹登记缺少与确认发言匹配的自动选段回执。")
    row = rows[0]
    candidates = json.loads(row["probes"])
    probes = probe_intervals(candidates, MAX_VOICE_PROBES + 1)
    embedding = row["voiceprint_embedding_id"]
    if row["status"] == "rejected":
        require(embedding is None, "未通过登记的样本仍有有效声纹向量。")
        return EnrollmentEvidence(row["operation_id"], row["contact"])
    selected = row["start_ms"], row["end_ms"]
    segment = row["source_segment"]
    require(isinstance(segment, str) and RECORD_ID.fullmatch(segment)
            and any(selected == interval and segment == candidate.get("segment_id")
                    for interval, candidate in zip(probes, candidates)), "已登记片段不在该任务的自动选段回执中。")
    version = tuple(row[key] for key in ("speaker_model_id", "speaker_model_revision", "quality_revision"))
    require(embedding and all(isinstance(value, str) and value for value in version), "已登记声纹缺少有效向量或模型版本。")
    if stored_vector:
        require(row["vector_encoding"] == VOICEPRINT_ENCODING and isinstance(row["sealed_vector"], str)
                and row["sealed_vector"], "正式标定需要已登记的加密声纹。")
        return EnrollmentEvidence(row["operation_id"], row["contact"], selected, embedding, version,
                                  source["tenant_id"], row["sealed_vector"])
    return EnrollmentEvidence(row["operation_id"], row["contact"], selected, embedding, version)


def read_match_record(db, binding, source):
    rows = db.execute(f"""
        SELECT m.status, m.failure_code, m.contact, m.enrollment AS source_enrollment, m.source_segment AS probe_segment,
               m.speaker_model_id, m.speaker_model_revision, m.score IS NOT NULL AS scored,
               receipt.record_timer_id, receipt.operation_id, receipt.finished_at, receipt.probe_candidates,
               receipt.gallery_sha256, receipt.selection_sha256, receipt.matching_timers,
               receipt.gallery_versions, receipt.selection_versions
        FROM transcript_segment s
        JOIN speaker_voice_match m ON m.recording = s.recording AND m.tenant_id = s.tenant_id
             AND m.speaker_label = s.model_speaker_label AND m.deleted = FALSE
        {CURRENT_VOICE_MATCH_RECEIPT}
        WHERE s.transcript_segment_id = %s AND s.recording = %s AND s.tenant_id = %s
            AND s.derived = FALSE AND s.deleted = FALSE
    """, (source["attempts"], source["finished_at"], binding.segment_id, binding.recording_id, source["tenant_id"])).fetchall()
    require(len(rows) == 1, "原始发言缺少对应的自动声纹比对记录。")
    row = rows[0]
    if row["record_timer_id"] is None and row["status"] == "unknown" and row["failure_code"] == "recorder.voice_sample_unavailable":
        return None
    require(row["finished_at"] is not None and isinstance(row["probe_candidates"], str), "声纹比对缺少本次分析的自动选段回执。")
    require(row["matching_timers"] == 1 and row["gallery_versions"] <= 1 and row["selection_versions"] <= 1,
            "当前声纹比对有多份不一致的任务证据，请重新验收。")
    return row


def read_match_probes(db, binding, source):
    row = read_match_record(db, binding, source)
    if row is None:
        return ()
    probes = probe_intervals(json.loads(row["probe_candidates"]))
    require(probes, "已完成的自动比对任务缺少候选片段。")
    return probes


def read_selected_match(db, binding, source):
    row = read_match_record(db, binding, source)
    if row is None:
        return None
    if not row["scored"]:
        require(row["failure_code"] in VOICE_QUALITY_REJECTIONS, "自动声纹比对未完成有效打分，请复跑。")
        return None
    selected = selected_match_interval(row, source["duration_ms"])
    require(selected is not None and valid_sha256(row["selection_sha256"])
            and selection_digest(row, selected) == row["selection_sha256"],
            "实际比对片段与自动选段完成回执不符。")
    require(MIN_SAMPLE_MS <= selected[1] - selected[0] <= MAX_SAMPLE_SECONDS * 1000, "实际比对片段时长无效。")
    model = row["speaker_model_id"], row["speaker_model_revision"]
    require(all(isinstance(value, str) and value for value in (*model, row["operation_id"]))
            and valid_sha256(row["gallery_sha256"]), "自动声纹比对缺少完成回执的模型或登记库证据。")
    return MatchEvidence(row["operation_id"], selected, row["gallery_sha256"], row["selection_sha256"], model)


def by_distance(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row.distance_cm].append(row)
    return groups


def by_device_distance(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row.device, row.distance_cm)].append(row)
    return groups


def partition(cases, limits):
    groups = {split: [case for case in cases if case.split == split] for split in SPLITS}
    enrolled = {case.speaker for case in groups["enrollment"]}
    require(enrolled, "需要至少一个已登记说话人。")
    require(any(groups[split] for split in SPLITS[1:]), "需要独立的比对样本。")
    if limits is None:
        return groups, enrolled
    require(len(enrolled) >= 2, "分差标定需要至少两位已登记说话人。")
    latest_gallery_recording_day = max(case.capture_day for case in groups["enrollment"])
    unknown = []
    trial_sessions = set()
    trial_recordings = set()
    distances = {case.distance_cm for case in groups["calibration"]}
    require(len(distances) >= 2 and distances == {case.distance_cm for case in groups["validation"]},
            "标定组和验收组须覆盖相同的至少两个拾音距离。")
    conditions = {split: by_device_distance(groups[split]) for split in SPLITS[1:]}
    require(conditions["calibration"].keys() == conditions["validation"].keys(),
            "标定组和验收组须覆盖相同的设备与拾音距离组合。")
    for split in SPLITS[1:]:
        probes = groups[split]
        speakers = {case.speaker for case in probes}
        require(enrolled <= speakers, "标定组和验收组都需要覆盖每一位已登记说话人。")
        unknown.append(speakers - enrolled)
        for (device, distance), rows in sorted(conditions[split].items()):
            counts = Counter(case.speaker in enrolled for case in rows)
            require(min(counts[True], counts[False]) >= limits["min_cases_per_group"],
                    f"{split} 的 {device} {distance} 厘米组中，已登记和未知样本须分别达到最少次数。")
        for case in probes:
            require(case.capture_day > latest_gallery_recording_day,
                    f"{case.session} 的比对录音须晚于整个声纹库的登记录音。")
            key = (case.speaker, case.session)
            require(key not in trial_sessions, "同一说话人的同一次录音只能计为一次独立比对。")
            trial_sessions.add(key)
            if case.runtime is not None:
                recording = case.speaker, case.runtime.recording_id
                require(recording not in trial_recordings, "同一说话人的同一条 Recorder 录音只能计为一次独立比对。")
                trial_recordings.add(recording)
    require(not unknown[0] & unknown[1], "未知说话人须在标定组与验收组分开。")
    return groups, enrolled


def check_plan(path, acceptance_path=None):
    cases, limits, _ = manifest(path, diagnostic=False, plan=True)
    groups, enrolled = partition(cases, limits or {"min_cases_per_group": 1})
    require(len(enrolled) >= CROSS_DAY_CONTACTS_REQUIRED,
            f"完整跨天验收须安排至少 {CROSS_DAY_CONTACTS_REQUIRED} 位登记人物。")
    require_product_pickup_endpoints(by_device_distance(groups["calibration"]))
    report = {
        "status": "collection_plan_valid",
        "time_zone": cases[0].time_zone.key,
        "enrollment_people": len(enrolled),
        "limits_configured": limits is not None,
        "min_cases_per_group": limits["min_cases_per_group"] if limits else None,
        "splits": {},
    }
    for split, rows in groups.items():
        conditions = []
        for (device, distance), trials in sorted(by_device_distance(rows).items()):
            known = sum(trial.speaker in enrolled for trial in trials)
            conditions.append({"device": device, "distance_cm": distance, "known": known, "unknown": len(trials) - known})
        report["splits"][split] = {
            "planned_dates": sorted({date.fromordinal(row.capture_day).isoformat() for row in rows}),
            "planned_sessions": len({row.session for row in rows}),
            "planned_trials": len(rows),
            "by_device_distance": conditions,
        }
    if acceptance_path is not None:
        report["acceptance_plan"] = check_acceptance_plan(acceptance_path, cases, groups["enrollment"], enrolled, limits)
    return report


def check_acceptance_plan(path, cases, enrollment, enrolled, limits):
    plan = json.loads(path.read_bytes())
    require(isinstance(plan, dict) and plan.keys() == {"version", "recordings"}
            and type(plan["version"]) is int and plan["version"] == 1
            and isinstance(plan["recordings"], list) and plan["recordings"], "完整验收采集计划的版本或录音清单无效。")
    required = {"id", "date", "participants", "scenarios", "device", "environment", "distance_cm", "planned_minutes"}
    scenarios = ACCEPTANCE_SCENARIOS.keys() - {"cross-day", "distance-endpoints"}
    reserved = {case.session for case in cases}
    latest_enrollment = max(case.capture_day for case in enrollment)
    planned_cases = defaultdict(list)
    days = defaultdict(list)
    identity_conditions = defaultdict(Counter)
    participants, identifiers, distances = set(), set(), set()
    long_gap = []
    for index, row in enumerate(plan["recordings"], 1):
        prefix = f"完整验收第 {index} 条录音"
        require(isinstance(row, dict) and required <= row.keys() <= required | {"long_gap_speaker"}
                and isinstance(row["id"], str) and IDENTIFIER.fullmatch(row["id"]), f"{prefix}的场次编号或字段无效。")
        name = row["id"]
        require(name not in reserved and name not in identifiers, f"场次 {name} 与标定、登记、独立阈值验收或其他产品验收场次重复。")
        identifiers.add(name)
        require(isinstance(row["date"], str), f"{prefix}缺少录制日期。")
        day = date.fromisoformat(row["date"])
        require(day.toordinal() > latest_enrollment, f"场次 {name} 须安排在声纹库最后一次登记录音之后。")
        require(all(isinstance(row[key], str) and row[key].strip() for key in ("device", "environment"))
                and type(row["distance_cm"]) is int and row["distance_cm"] > 0
                and type(row["planned_minutes"]) is int and row["planned_minutes"] > 0,
                f"场次 {name} 缺少设备、环境、有效距离或时长。")
        aliases, tags = row["participants"], row["scenarios"]
        require(isinstance(aliases, list) and aliases and all(isinstance(alias, str) and IDENTIFIER.fullmatch(alias) for alias in aliases)
                and len(set(aliases)) == len(aliases), f"场次 {name} 的匿名参与者编号无效或重复。")
        require(isinstance(tags, list) and tags and all(isinstance(tag, str) and tag in scenarios for tag in tags)
                and len(set(tags)) == len(tags), f"场次 {name} 的验收场景无效或重复。")
        require("single" not in tags or len(aliases) == 1, f"场次 {name} 的单人录音须安排一位说话人。")
        require(not ({"three-turns", "three-overlap"} & set(tags)) or len(aliases) == 3,
                f"场次 {name} 的三人对话须安排三位说话人。")
        require(not {"three-turns", "three-overlap"} <= set(tags), f"场次 {name} 须分别录制三人轮流和三人交叉两组录音。")
        require("new-person" not in tags or bool(set(aliases) - enrolled), f"场次 {name} 须安排一位未登记的新人员。")
        require("long-session" not in tags or 30 <= row["planned_minutes"] <= 60, f"场次 {name} 须安排 30～60 分钟的连续录音。")
        if "long_gap_speaker" in row:
            speaker = row["long_gap_speaker"]
            require(isinstance(speaker, str) and speaker in enrolled and speaker in aliases and "long-session" in tags,
                    f"场次 {name} 的跨窗口验收须由参加这条长录音的已登记人物完成。")
            long_gap.append({"recording": name, "speaker": speaker})
        for tag in tags:
            planned_cases[tag].append(name)
        identity_conditions[row["device"], row["distance_cm"]].update(alias in enrolled for alias in aliases)
        participants.update(aliases)
        distances.add(row["distance_cm"])
        days[day.isoformat()].append(name)
    require(enrolled <= participants, "完整验收须为每位已登记人物安排后续录音。")
    calibrated_conditions = by_device_distance(case for case in cases if case.split == "calibration")
    require_product_pickup_coverage(identity_conditions, calibrated_conditions)
    require_scenarios(sorted(scenarios - planned_cases.keys()))
    require(long_gap, "完整验收须安排一位已登记人物在长录音的不同窗口再次发言。")
    minimum = limits["min_cases_per_group"] if limits else 0
    conditions = []
    for (device, distance), counts in sorted(identity_conditions.items()):
        known, unknown = counts[True], counts[False]
        for name, count in (("已登记", known), ("未知", unknown)):
            require(not 0 < count < minimum,
                    f"产品验收的 {device}（{distance} 厘米）仅安排了 {count} 次{name}人物试验，要求至少 {minimum} 次。")
        conditions.append({"device": device, "distance_cm": distance, "known": known, "unknown": unknown})
    return {"planned_recordings": len(identifiers), "recordings_by_date": dict(sorted(days.items())),
            "planned_scenarios": dict(sorted(planned_cases.items())), "planned_distances_cm": sorted(distances),
            "registered_people_with_later_recording": len(enrolled), "long_gap_trials": long_gap,
            "planned_identity_trials_by_device_distance": conditions}


def read_clip(path):
    try:
        with wave.open(str(path), "rb") as audio:
            frames = audio.getnframes()
            require((audio.getframerate(), audio.getsampwidth(), audio.getnchannels(), audio.getcomptype()) == (RATE, 2, 1, "NONE"),
                    "声纹样本须为 16 kHz、16 位、单声道 PCM WAV。")
            require(MIN_SAMPLE_MS * RATE <= frames * 1000 <= MAX_SAMPLE_SECONDS * RATE * 1000,
                    "候选片段须介于 2.2 秒和 12 秒之间。")
            pcm = audio.readframes(frames)
            require(len(pcm) == 2 * frames, "候选片段的音频数据不完整。")
    except (OSError, EOFError, wave.Error) as error:
        raise ValueError("无法打开候选 WAV 文件。") from error
    return ProbeAudio(pack_wave(pcm), hashlib.sha256(pcm).digest())


def pack_wave(pcm):
    standard = io.BytesIO()
    with wave.open(standard, "wb") as audio:
        audio.setparams((1, 2, RATE, len(pcm) // 2, "NONE", "not compressed"))
        audio.writeframes(pcm)
    return standard.getvalue()


def probe_within_span(start_ms, end_ms, cuts):
    after = bisect_right(cuts, start_ms * RATE // 1000)
    return after == len(cuts) or (end_ms - 1) * RATE // 1000 < cuts[after]


def read_contextual_probes(path, probes, cuts=()):
    try:
        with wave.open(str(path), "rb") as audio:
            frames = audio.getnframes()
            require((audio.getframerate(), audio.getsampwidth(), audio.getnchannels(), audio.getcomptype()) == (RATE, 2, 1, "NONE"),
                    "声纹原录音须为 16 kHz、16 位、单声道 PCM WAV。")
            require(frames > 0, "声纹原录音为空。")
            duration_ms = (frames * 1000 + RATE - 1) // RATE
            for start_ms, end_ms in probes:
                require(end_ms <= duration_ms, "声纹候选区间超出了原录音。")
                if not probe_within_span(start_ms, end_ms, cuts):
                    continue
                start = start_ms * RATE // 1000
                after = bisect_right(cuts, start)
                span_start, span_end = cuts[after - 1] if after else 0, cuts[after] if after < len(cuts) else frames
                end = min(span_end, end_ms * RATE // 1000)
                left, right = voice_context(span_end - span_start, start - span_start, end - span_start)
                left, right = left + span_start, right + span_start
                audio.setpos(left)
                context = audio.readframes(right - left)
                require(len(context) == (right - left) * 2, "声纹原录音的上下文音频不完整。")
                bounds = start - left, end - left
                sample = context[bounds[0] * 2:bounds[1] * 2]
                yield ProbeAudio(pack_wave(context), hashlib.sha256(sample).digest(), bounds,
                                 hashlib.sha256(context).digest(), (start_ms, end_ms))
    except (OSError, EOFError, wave.Error) as error:
        raise ValueError("无法打开声纹原录音 WAV 文件。") from error


def extract(wav, probe=None):
    result = extract_with_outcome(wav, probe)
    if result.rejection is None:
        return result.version, result.weight, result.embedding


@dataclass(frozen=True)
class VoiceAssessment:
    version: tuple[str, str, str]
    weight: float | None = None
    embedding: list[float] | None = None
    rejection: str | None = None
    low_level: bool = False


def extract_with_outcome(wav, probe=None):
    headers = {"Content-Type": "audio/wav", "X-Job-ID": uuid.uuid4().hex}
    if probe is not None:
        headers["X-Voice-Probe"] = f"{probe[0]}:{probe[1]}"
    if token := inference_token_from_environment():
        headers["Authorization"] = "Bearer " + token
    for wait in (0, 0.5, 1, 2, 4):
        time.sleep(wait)
        connection = http.client.HTTPConnection("127.0.0.1", 8000, timeout=45)
        try:
            connection.request("POST", "/v1/voiceprint", wav, headers)
            response = connection.getresponse()
            payload = response.read(16385)
            require(len(payload) <= 16384, "本地推理响应超出上限。")
            result = json.loads(payload)
        finally:
            connection.close()
        require(isinstance(result, dict), "本地推理响应无效。")
        if response.status == 503 and result.get("code") == "model_busy":
            continue
        if response.status == 503 and result.get("code") == OVERLAP_UNAVAILABLE:
            raise ValueError("本地声纹质检模型未就绪，请检查推理服务配置。")
        rejected = response.status == 422 and result.get("code") in {
            "voice_sample_duration", "voice_sample_quiet", "voice_sample_clipped", "voice_sample_overlap", "voice_sample_speaker_turn",
        }
        require((response.status == 200 or rejected) and result.get("version") == 1,
                f"本地 CAM++ 请求失败（HTTP {response.status}）。")
        version = tuple(result.get(key) for key in ("model", "model_revision", "quality_version"))
        require(all(isinstance(value, str) and value for value in version), "推理响应缺少模型或质量规则版本。")
        if rejected:
            return VoiceAssessment(version, rejection=result["code"])
        unit_vector(result.get("embedding"))
        voiced, quality, low_level = result.get("voiced_ms"), result.get("quality"), result.get("low_level", False)
        duration_ms = (probe[1] - probe[0]) * 1000 // RATE if probe is not None else MAX_SAMPLE_SECONDS * 1000
        require(type(voiced) is int and MIN_VOICED_MS <= voiced <= duration_ms
                and type(quality) in (int, float) and 0 <= quality <= 1 and type(low_level) is bool,
                "推理响应中的语音质量无效。")
        return VoiceAssessment(version, voiced * quality, result["embedding"], low_level=low_level)
    raise ValueError("本地推理服务持续繁忙，请稍后重试。")


def voice_selection_revision(quality, clustering):
    return VOICE_SELECTION_REVISION + hashlib.sha256(f"{quality}\0{clustering}".encode()).hexdigest()[:32]


def verify_selected_voice(case, interval):
    if case.reference_segments is None:
        return
    require(interval is not None, f"{case.session} 的自动选段缺少原录音时间。")
    start, end = interval
    outcome = reference_voice(case.reference_segments, start, end, case.speaker, MIN_VOICED_MS)["outcome"]
    reasons = {
        "mixed": "含重叠发言", "multiple_speakers": "含先后发言的不同说话人",
        "different": "与预期说话人不同", "insufficient_reference": "人工发言证据不足",
    }
    require(outcome == "same", f"{case.split} 的 {case.session} / {case.speaker} 自动选段 "
            f"{start}–{end} 毫秒{reasons.get(outcome, '无法核对')}。请核对人工参考与 Recorder 选段。")


def read_registered_vector(vault, binding, evidence):
    buffer = bytearray(VOICEPRINT_VECTOR_BYTES)
    try:
        vault.decrypt_into(evidence.tenant_id, binding.enrollment_id, evidence.sealed_vector, buffer)
        vector = list(struct.unpack(f"<{VOICEPRINT_VECTOR_BYTES // 4}f", buffer))
        unit_vector(vector)
        return vector
    finally:
        buffer[:] = bytes(len(buffer))


def evaluate_cases(groups, raw, references=None):
    runtime_groups = groups if any(case.runtime for cases in groups.values() for case in cases) else None
    if runtime_groups is not None:
        groups = resolve_runtime_cases(runtime_groups, LOCAL_DSN_FILE, references)
    version_prefix = b"recorder-voice-calibration-v4\n" if references is None else b"recorder-voice-calibration-v6\n"
    content = hashlib.sha256(version_prefix + raw)
    if references is not None:
        content.update(f"reference_corpus_sha256={references.sha256}\n".encode())
    seen = set()
    recordings, recording_splits = {}, {}
    vectors = {split: [] for split in SPLITS}
    version = None
    vault = None
    for split, cases in groups.items():
        for case in cases:
            best = None
            if case.recording is None:
                inputs = sorted((read_clip(clip) for clip in case.clips), key=lambda clip: -len(clip.wav))
            else:
                if case.recording not in recordings:
                    with case.recording.open("rb") as source:
                        recordings[case.recording] = hashlib.file_digest(source, "sha256").digest()
                digest = recordings[case.recording]
                require(case.wav_sha256 is None or case.wav_sha256 == digest, "WAV 与 Recorder 的来源音频指纹不一致。")
                require(recording_splits.setdefault(digest, split) == split, "同一份原录音不能跨组使用。")
                content.update(digest)
                if case.runtime_recorded_at_ms is not None:
                    content.update(f"recorded_at={case.runtime_recorded_at_ms}\n".encode())
                if case.runtime_clustering:
                    content.update(f"speaker_clustering={case.runtime_clustering}\n".encode())
                if case.capture_cuts:
                    content.update(json.dumps(case.capture_cuts).encode())
                inputs = read_contextual_probes(case.recording, case.probes, case.capture_cuts)
            evidence = case.enrollment_evidence
            match = case.match_evidence
            if evidence is not None:
                content.update(evidence.execution_id.encode())
                if evidence.embedding_id is not None:
                    content.update(evidence.embedding_id.encode())
            if match is not None:
                content.update(json.dumps((match.execution_id, match.gallery_sha256, match.selection_sha256)).encode())
            for index, clip in enumerate(inputs):
                if index == MAX_CLIPS and best is not None:
                    break
                require(clip.sample_digest not in seen, "清单包含内容相同的候选音频。")
                seen.add(clip.sample_digest)
                content.update(clip.sample_digest)
                if clip.context_digest is not None:
                    content.update(clip.context_digest)
                assessment = extract_with_outcome(clip.wav, clip.bounds)
                model = assessment.version
                if case.runtime is not None:
                    model = model[0], model[1], voice_selection_revision(model[2], case.runtime_clustering)
                if version is None:
                    version = model
                require(version == model, "一轮标定的模型和质量规则版本必须一致。")
                if assessment.rejection is not None:
                    require(evidence is None, "已登记片段未通过当前质量检查，请用当前版本重新登记后验收。")
                    require(match is None, "实际比对片段未通过当前质量检查，请用当前版本复跑。")
                    continue
                if evidence is not None:
                    require(evidence.version == model, "已登记声纹与当前推理的模型或质量规则版本不一致，请重新登记后验收。")
                if match is not None:
                    require(match.model == model[:2], "实际比对回执与当前声纹模型不一致，请复跑。")
                rank = not assessment.low_level, assessment.weight
                if best is None or rank > best[0]:
                    best = (rank, assessment.embedding, clip.source_interval)
            if best is not None:
                verify_selected_voice(case, best[2])
            vector = None if best is None else best[1]
            if vector is not None and evidence is not None and references is not None:
                if vault is None:
                    key = read_voiceprint_key(audio_root().parent, external_voiceprint_key())
                    require(key is not None, "正式标定需要当前 Recorder 的声纹密钥。")
                    vault = VoiceprintVault(key)
                    del key
                vector = read_registered_vector(vault, case.runtime, evidence)
                content.update(hashlib.sha256(evidence.sealed_vector.encode()).digest())
            vectors[split].append((case, vector))
    require(any(embedding is not None for rows in vectors.values() for _, embedding in rows), "没有通过质量检查的声纹样本。")
    if runtime_groups is not None:
        require(resolve_runtime_cases(runtime_groups, LOCAL_DSN_FILE, references) == groups, "标定期间来源录音或自动选段回执发生变化。")
    content.update(json.dumps(version).encode("utf-8"))
    return vectors, version, content.hexdigest()


def latest_enrollment_days(cases):
    days = {}
    for case in cases:
        days[case.speaker] = max(days.get(case.speaker, case.capture_day), case.capture_day)
    return days


def rank_contacts(embedding, references):
    """Match Recorder's per-contact maximum across all batches, including ties."""
    best = {}
    for offset in range(0, len(references), MAX_MATCH_REFERENCES):
        batch = references[offset:offset + MAX_MATCH_REFERENCES]
        scores = cosine_scores({"version": 1, "probe": embedding, "references": [vector for _, vector in batch]})["scores"]
        for (person, _), score in zip(batch, scores, strict=True):
            best[person] = max(best.get(person, -1.0), score)
    return sorted(best.items(), key=lambda item: (-item[1], item[0]))


def score_trials(probes, gallery):
    enrollment_days = latest_enrollment_days(case for case, _ in gallery)
    references = [(case.speaker, vector) for case, vector in gallery]
    trials = []
    for case, embedding in probes:
        latest = enrollment_days.get(case.speaker)
        known = latest is not None
        elapsed = case.capture_day - latest if known else None
        context = dict(distance_cm=case.distance_cm, days_since_latest_enrollment=elapsed,
                       device=case.device, environment=case.environment, session=case.session)
        ranked = rank_contacts(embedding, references) if embedding is not None else []
        if not ranked:
            trials.append(Trial(known, False, None, None, **context))
            continue
        leader, score = ranked[0]
        gap = score - ranked[1][1] if len(ranked) > 1 else None
        trials.append(Trial(known, leader == case.speaker, score, gap, **context))
    return trials


def score_summary(trials, profile=None):
    counts = {"known": Counter(), "unknown": Counter()}
    for trial in trials:
        result = counts["known" if trial.known else "unknown"]
        result["total"] += 1
        if trial.score is None:
            outcome = "quality_rejected"
        elif profile is None:
            outcome = "scored"
        elif trial.score < profile["review_threshold"]:
            outcome = "rejected"
        elif trial.score < profile["candidate_threshold"] or (trial.gap is not None and trial.gap < profile["minimum_gap"]):
            outcome = "review"
        else:
            outcome = "correct_candidate" if trial.leader_is_correct else "false_candidate"
        result[outcome] += 1
        if trial.known and trial.leader_is_correct:
            result["correct_top_rank"] += 1
    return {group: dict(count) for group, count in counts.items()}


def zero_unknown_candidate_conflicts(trials):
    compared = [trial for trial in trials if trial.score is not None and trial.gap is not None
                and (not trial.known or trial.leader_is_correct)]
    known = sum(trial.known for trial in compared)
    evidence = {"correct_top_rank_compared": known, "unknown_compared": len(compared) - known,
                "known_samples_blocked": 0}
    strongest_unknown = None
    retained_scores = []
    most_retained = 0
    # Unknowns with the same gap must already be in scope when considering a known sample.
    for trial in sorted(compared, key=lambda item: (-item.gap, item.known)):
        if not trial.known:
            if strongest_unknown is None or trial.score > strongest_unknown.score:
                strongest_unknown = trial
                # As the gap floor falls, the score needed to exclude every
                # remaining unknown can only rise. Removed scores never return.
                while retained_scores and retained_scores[0] <= trial.score:
                    heapq.heappop(retained_scores)
        elif strongest_unknown is not None and strongest_unknown.score >= trial.score:
            evidence["known_samples_blocked"] += 1
            if "example" not in evidence:
                evidence["example"] = {kind: {"session": item.session, "device": item.device,
                                             "distance_cm": item.distance_cm, "score": item.score, "gap": item.gap}
                                       for kind, item in (("known", trial), ("unknown", strongest_unknown))}
        elif trial.gap > 0 and trial.score > -1:
            # A valid profile requires a positive gap and a score above review.
            heapq.heappush(retained_scores, trial.score)
            most_retained = max(most_retained, len(retained_scores))
    evidence["max_correct_with_shared_cutoffs"] = most_retained
    evidence["min_correct_lost_with_shared_cutoffs"] = known - most_retained
    return evidence


def score_rates(summary):
    known, unknown = (Counter(summary[group]) for group in ("known", "unknown"))
    return {
        "correct_candidate_rate": known["correct_candidate"] / known["total"] if known["total"] else None,
        "wrong_known_candidate_rate": known["false_candidate"] / known["total"] if known["total"] else None,
        "unknown_false_candidate_rate": unknown["false_candidate"] / unknown["total"] if unknown["total"] else None,
        "known_rejection_rate": (known["rejected"] + known["quality_rejected"]) / known["total"] if known["total"] else None,
        "unknown_rejection_rate": unknown["rejected"] / unknown["total"] if unknown["total"] else None,
    }


def diagnostic_score_ranges(trials):
    scores = {"known": [], "unknown": []}
    for trial in trials:
        if trial.score is not None:
            scores["known" if trial.known else "unknown"].append(trial.score)
    return {group: {"min": min(values), "median": median(values), "max": max(values)} if values else None
            for group, values in scores.items()}


def threshold_between(excluded, accepted):
    midpoint = excluded + (accepted - excluded) / 2
    return midpoint if midpoint > excluded else accepted


def tune(trials, limits):
    """Find one set of cutoffs that satisfies every calibration device and distance."""
    conditions = by_device_distance(trials)
    population = {condition: Counter(trial.known for trial in rows) for condition, rows in conditions.items()}
    required_scores = []
    for condition, rows in conditions.items():
        scored_unknown = sorted(trial.score for trial in rows if not trial.known and trial.score is not None)
        target = ceil(limits["min_unknown_rejection_rate"] * population[condition][False])
        if target > len(scored_unknown):
            return None
        if target:
            required_scores.append(scored_unknown[target - 1])
    review = -1.0
    if required_scores:
        rejected_score = max(required_scores)
        following = min((trial.score for trial in trials if trial.score is not None and trial.score > rejected_score), default=1.0)
        review = threshold_between(rejected_score, following)
    if review >= 1:
        return None
    for condition, rows in conditions.items():
        known_rejected = sum(trial.known and (trial.score is None or trial.score < review) for trial in rows)
        if known_rejected > limits["max_known_rejection_rate"] * population[condition][True]:
            return None
    return tune_candidates(trials, limits, review, population)


def tune_candidates(trials, limits, review, population):
    """Search score and margin boundaries above a fixed review threshold."""
    eligible = [trial for trial in trials if trial.score is not None and trial.score > review and trial.gap is not None and trial.gap > 0]
    ordered_by_gap = sorted(eligible, key=lambda trial: -trial.gap)
    best, best_rank = None, None
    previous_cutoff = review
    for cutoff in sorted({trial.score for trial in eligible}):
        candidate = threshold_between(previous_cutoff, cutoff)
        previous_cutoff = cutoff
        counts = {condition: {True: Counter(total=totals[True]), False: Counter(total=totals[False])}
                  for condition, totals in population.items()}
        previous_gap = None
        for trial in ordered_by_gap:
            if trial.score < cutoff:
                continue
            if trial.gap != previous_gap and previous_gap is not None:
                gap = threshold_between(trial.gap, previous_gap)
                best, best_rank = rank_cutoffs(counts, limits, (review, candidate, gap), best, best_rank)
            counts[(trial.device, trial.distance_cm)][trial.known]["correct_candidate" if trial.leader_is_correct else "false_candidate"] += 1
            previous_gap = trial.gap
        if previous_gap is not None:
            gap = threshold_between(0, previous_gap)
            best, best_rank = rank_cutoffs(counts, limits, (review, candidate, gap), best, best_rank)
    return best


def rank_cutoffs(counts, limits, cutoffs, best, best_rank):
    if any(not candidate_rates_pass(group[True], group[False], limits) for group in counts.values()):
        return best, best_rank
    review, candidate, gap = cutoffs
    rank = (sum(group[True]["correct_candidate"] for group in counts.values()),
            -sum(group[True]["false_candidate"] for group in counts.values()),
            -sum(group[False]["false_candidate"] for group in counts.values()), candidate, gap)
    if best_rank is None or rank > best_rank:
        return {"review_threshold": review, "candidate_threshold": candidate, "minimum_gap": gap}, rank
    return best, best_rank


def run(path, diagnostic, reference_path=None):
    cases, limits, raw = manifest(path, diagnostic)
    groups, enrolled = partition(cases, limits)
    references = None
    if not diagnostic:
        require(reference_path is not None, "正式标定须通过 --reference-corpus 提供人工参考清单。")
        corpus, digest, _, time_zone = load_annotated_corpus(reference_path)
        require(time_zone == cases[0].time_zone, "人工参考清单和标定清单须使用同一时区。")
        references = ReferenceCorpus({row["source_sha256"]: row for row in corpus.values()}, digest)
    samples, version, evaluation_id = evaluate_cases(groups, raw, references)
    gallery = [(case, vector) for case, vector in samples["enrollment"] if vector is not None]
    require({case.speaker for case, _ in gallery} == enrolled, "至少一位已登记说话人缺少通过质量检查的录音。")
    trials = {split: score_trials(samples[split], gallery) for split in SPLITS[1:]}
    model, revision, quality = version
    report = {
        "evaluation_id": evaluation_id, "model_id": model, "model_revision": revision, "quality_version": quality,
        "enrollment": {"speakers": len(enrolled), "accepted": len(gallery), "total": len(samples["enrollment"])},
        "limits": limits,
    }
    if not diagnostic:
        report["version"] = CALIBRATION_REPORT_VERSION
        report["enrollment_vector_source"] = CALIBRATION_VECTOR_SOURCE
        report["reference_corpus_sha256"] = references.sha256
        report["enrollment_gallery_sha256"] = enrolled_gallery_fingerprint(case for case, _ in gallery)
        for split in SPLITS[1:]:
            report[f"{split}_wav_sha256"] = sorted({case.wav_sha256.hex() for case, _ in samples[split]})
        report["selected_voice_verified"] = {
            split: sum(embedding is not None for _, embedding in rows) for split, rows in samples.items()
        }
        report["sample_input"] = "original_recording_context"
        report["probe_source"] = CALIBRATION_PROBE_SOURCE
        report["speaker_clustering"] = gallery[0][0].runtime_clustering
        report["time_zone"] = cases[0].time_zone.key
        report["recording_date_sources"] = {
            split: dict(Counter("recorder" if case.runtime_recorded_at_ms is not None else "manifest"
                                for case, _ in rows))
            for split, rows in samples.items()
        }
    thresholds = None if diagnostic else tune(trials["calibration"], limits)
    for split, rows in trials.items():
        distance_groups = by_distance(rows)
        conditions = by_device_distance(rows)
        day_groups = defaultdict(list)
        environment_groups = defaultdict(list)
        for trial in rows:
            if trial.days_since_latest_enrollment is not None:
                day_groups[trial.days_since_latest_enrollment].append(trial)
            if trial.environment:
                environment_groups[trial.environment].append(trial)
        unmeasured = distance_groups.pop(None, [])
        device_distances = [
            {"device": device, "distance_cm": distance, "counts": score_summary(conditions[device, distance], thresholds)}
            for device, distance in sorted(conditions, key=lambda item: (item[0], item[1] is None, item[1] or 0))
        ]
        report[split] = {
            "totals": score_summary(rows, thresholds),
            "by_distance_cm": {distance: score_summary(rows, thresholds) for distance, rows in sorted(distance_groups.items())},
            "by_device_distance": device_distances,
            "by_environment": {environment: score_summary(rows, thresholds) for environment, rows in sorted(environment_groups.items())},
            "by_days_since_latest_enrollment": {days: score_summary(rows, thresholds)["known"] for days, rows in sorted(day_groups.items())},
        }
        if unmeasured:
            report[split]["distance_unrecorded"] = score_summary(unmeasured, thresholds)
        if diagnostic:
            report[split]["top_score_ranges"] = diagnostic_score_ranges(rows)
        if thresholds is not None:
            report[split]["rates"] = score_rates(report[split]["totals"])
            report[split]["failed_distances_cm"] = [distance for distance, summary in report[split]["by_distance_cm"].items()
                                                   if not passes(summary, limits)]
            report[split]["failed_device_distances"] = [
                {"device": item["device"], "distance_cm": item["distance_cm"]}
                for item in device_distances if not passes(item["counts"], limits)
            ]
        if diagnostic or thresholds is None or report[split].get("failed_device_distances"):
            report[split]["zero_unknown_candidate_conflicts"] = zero_unknown_candidate_conflicts(rows)
            for item in device_distances:
                group = conditions[item["device"], item["distance_cm"]]
                item["zero_unknown_candidate_conflicts"] = zero_unknown_candidate_conflicts(group)
    if any("zero_unknown_candidate_conflicts" in report[split] for split in trials):
        report["zero_unknown_candidate_conflicts_across_splits"] = zero_unknown_candidate_conflicts(
            trial for rows in trials.values() for trial in rows)
    if diagnostic:
        return report | {"status": "diagnostic"}
    if thresholds is None or report["calibration"]["failed_device_distances"]:
        return report | {"status": "calibration_failed"}
    if report["validation"]["failed_device_distances"]:
        return report | {"status": "validation_failed"}
    return report | {"status": "passed", "profile": {
        "key": "campp-" + evaluation_id[:24], "evaluation_id": evaluation_id,
        "model_id": model, "model_revision": revision, "quality_version": quality, **thresholds,
    }}


def enrolled_gallery_fingerprint(cases):
    entries = []
    for case in cases:
        evidence = case.enrollment_evidence
        require(case.runtime is not None and evidence is not None and evidence.embedding_id,
                "正式标定缺少用于比对的登记声纹库证据。")
        entries.append((case.runtime.enrollment_id, evidence.embedding_id, evidence.contact_id))
    return voice_gallery_fingerprint(entries)


def write_profile(path, profile):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        draft = Path(stream.name)
        try:
            json.dump(profile, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.link(draft, path)
        finally:
            draft.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--diagnostic", action="store_true", help="仅输出模型和打分链路的诊断结果")
    output.add_argument("--check-plan", action="store_true", help="采集前检查日期、人员、距离和设备覆盖")
    output.add_argument("--profile", type=Path, help="独立验收通过后写入新配置文件")
    parser.add_argument("--reference-corpus", type=Path, help="正式标定使用的固定录音人工参考清单")
    parser.add_argument("--acceptance-plan", type=Path, help="与声纹标定分开的产品验收采集计划，搭配 --check-plan 使用")
    args = parser.parse_args()
    if args.reference_corpus and (args.diagnostic or args.check_plan):
        parser.error("--reference-corpus 仅用于正式标定。")
    if args.acceptance_plan and not args.check_plan:
        parser.error("--acceptance-plan 仅用于采集前检查。")
    try:
        report = check_plan(args.manifest, args.acceptance_plan) if args.check_plan else run(args.manifest, args.diagnostic, args.reference_corpus)
        if args.profile and report["status"] == "passed":
            write_profile(args.profile, report["profile"])
    except ImportError:
        parser.exit(2, "声纹标定需要 scripts/requirements-local-storage.txt 中的声纹解密依赖。\n")
    except (OSError, ValueError, http.client.HTTPException) as error:
        label = "采集计划检查" if args.check_plan else "声纹标定"
        parser.exit(2, f"{label}失败：{error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] in {"passed", "diagnostic", "collection_plan_valid"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
