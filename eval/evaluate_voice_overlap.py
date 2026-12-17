"""Measure overlap decisions on fixed windows of annotated local recordings."""

import argparse
import hashlib
import json
import math
import tempfile
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evaluate_recordings import diarization, interval, require
from speaker_overlap import FRAME_SHIFT_SAMPLES, MIN_OVERLAP_FRAMES, MIN_SPEAKER_TURN_FRAMES, MODEL_SHA256, SpeakerOverlapDetector
from voiceprint import MAX_SAMPLE_SECONDS, MIN_VOICED_MS, SampleRejected, measure_quality


SAMPLE_RATE = 16000
WINDOW_MS = 3000
MIN_PROBE_MS = 2200
MIN_REFERENCE_OVERLAP_MS = math.ceil(MIN_OVERLAP_FRAMES * FRAME_SHIFT_SAMPLES * 1000 / SAMPLE_RATE)


def longest_overlap(spans):
    longest = end = start = 0
    for begin, finish in spans:
        if begin != end:
            start = begin
        end = finish
        longest = max(longest, end - start)
    return longest


def reference_class(segments, start, end):
    window = [
        {"start_ms": max(start, row["start_ms"]) - start, "end_ms": min(end, row["end_ms"]) - start, "speaker": row["speaker"]}
        for row in segments if row["start_ms"] < end and row["end_ms"] > start
    ]
    totals, _, spans = diarization(window, [])
    overlap = longest_overlap(spans)
    if overlap >= MIN_REFERENCE_OVERLAP_MS:
        return "mixed", overlap
    if overlap:
        return "brief_overlap", overlap
    if len({segment["speaker"] for segment in window}) == 1 and totals["reference_speaker_ms"] >= MIN_VOICED_MS:
        return "solo", 0
    return "turns_or_silence", 0


def load_audio(base, case):
    filename = case["wav"]
    path = (base / filename).resolve()
    require(path.is_relative_to(base.resolve()), "音频必须位于同一份验收清单的目录内。")
    with path.open("rb") as file:
        require(hashlib.file_digest(file, "sha256").hexdigest() == case["source_sha256"], "验收音频 SHA-256 与清单不一致。")
        file.seek(0)
        with wave.open(file, "rb") as audio:
            require((audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getcomptype()) ==
                    (1, 2, SAMPLE_RATE, "NONE"), "需要 16 kHz、单声道、16 bit PCM WAV。")
            length = audio.getnframes()
            frames = audio.readframes(length)
            require(len(frames) == length * 2, "音频文件不完整。")
    duration = length * 1000 // SAMPLE_RATE
    require(type(case["duration_ms"]) is int and abs(duration - case["duration_ms"]) <= 10, "音频时长和活动标注不一致。")
    return np.frombuffer(frames, dtype="<i2"), min(duration, case["duration_ms"])


def probe_results(base, case, detector, compare_context=False):
    pcm, duration = load_audio(base, case)
    segments = case["segments"]
    require(isinstance(segments, list) and all(
        isinstance(row, dict) and interval(row["start_ms"], row["end_ms"], case["duration_ms"])
        and isinstance(row["speaker"], str) and bool(row["speaker"].strip()) for row in segments
    ), "活动标注时间或说话人编号无效。")
    for start in range(0, duration, WINDOW_MS):
        end = min(duration, start + WINDOW_MS)
        if end - start < MIN_PROBE_MS:
            break
        expected, overlap_ms = reference_class(segments, start, end)
        row = {"id": case["id"], "device": case["device"], "scene": case["scene"], "start_ms": start, "end_ms": end,
               "reference": expected, "reference_longest_overlap_ms": overlap_ms, "rejected_for_overlap": None}
        if expected in ("mixed", "solo"):
            begin, finish = start * SAMPLE_RATE // 1000, end * SAMPLE_RATE // 1000
            row["rejected_for_overlap"] = detector.has_overlap(pcm[begin:finish])
            if compare_context:
                row["context_overlap_rejected"], _ = detector.probe_activity(pcm, begin, finish)
        yield row


def counts(results):
    mixed = sum(row["reference"] == "mixed" for row in results)
    solo = sum(row["reference"] == "solo" for row in results)
    missed = sum(row["reference"] == "mixed" and row["rejected_for_overlap"] is False for row in results)
    rejected = sum(row["reference"] == "solo" and row["rejected_for_overlap"] is True for row in results)
    return {
        "mixed_probes": mixed, "mixed_allowed": missed, "mixed_allow_rate": missed / mixed if mixed else None,
        "solo_probes": solo, "solo_rejected": rejected, "solo_reject_rate": rejected / solo if solo else None,
        "brief_overlap_excluded": sum(row["reference"] == "brief_overlap" for row in results),
        "turns_or_silence_excluded": sum(row["reference"] == "turns_or_silence" for row in results),
    }


def by_field(results, field):
    groups = defaultdict(list)
    for row in results:
        groups[row[field]].append(row)
    return {key: counts(rows) for key, rows in sorted(groups.items())}


def read_manifest(manifest_path):
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    require(manifest["version"] == 1 and isinstance(manifest["cases"], list) and bool(manifest["cases"]), "缺少有效的重叠验收样本。")
    cases = manifest["cases"]
    require(len({case["id"] for case in cases}) == len({case["source_sha256"] for case in cases}) == len(cases), "验收样本编号或音频重复。")
    return manifest, hashlib.sha256(raw).hexdigest()


def evaluate(manifest_path, detector, compare_context=False):
    manifest, fingerprint = read_manifest(manifest_path)
    cases = manifest["cases"]
    results = [row for case in cases for row in probe_results(manifest_path.parent, case, detector, compare_context)]
    summary = counts(results)
    require(summary["mixed_probes"] > 0 and summary["solo_probes"] > 0, "验收需要同时覆盖混音和单人发言。")
    report = {"version": 1, "dataset": manifest["dataset"], "dataset_revision": manifest["dataset_revision"],
              "manifest_sha256": fingerprint, "model_sha256": MODEL_SHA256,
              "window_ms": WINDOW_MS, "minimum_probe_ms": MIN_PROBE_MS, "minimum_reference_overlap_ms": MIN_REFERENCE_OVERLAP_MS,
              "recordings": len(cases), "summary": summary, "by_device": by_field(results, "device"),
              "by_scene": by_field(results, "scene"), "probes": results}
    if compare_context:
        contextual = [{**row, "rejected_for_overlap": row.get("context_overlap_rejected")} for row in results]
        report["context"] = {"summary": counts(contextual), "by_device": by_field(contextual, "device"),
                             "by_scene": by_field(contextual, "scene")}
    return report


def assess_candidate(probe, case, pcm, detector):
    start, end = probe["start_ms"], probe["end_ms"]
    require(interval(start, end, pcm.size * 1000 // SAMPLE_RATE) and MIN_PROBE_MS <= end - start <= MAX_SAMPLE_SECONDS * 1000,
            "实际候选片段的时间或长度超出范围。")
    reference, overlap_ms = reference_class(case["segments"], start, end)
    result = {"start_ms": start, "end_ms": end, "reference": reference, "reference_longest_overlap_ms": overlap_ms}
    frames = pcm[start * SAMPLE_RATE // 1000:end * SAMPLE_RATE // 1000]
    with tempfile.NamedTemporaryFile(suffix=".wav") as temp:
        with wave.open(temp.name, "wb") as candidate:
            candidate.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            candidate.writeframes(frames.tobytes())
        try:
            voiced_ms, quality = measure_quality(temp.name)
        except SampleRejected as failure:
            return {**result, "quality_error": failure.code}
    return {**result, "score": voiced_ms * quality, "overlap_rejected": detector.has_overlap(frames)}


def selection_counts(rows):
    summary = Counter(predicted_speaker_groups=len(rows))
    for row in rows:
        summary["timeline_candidates"] += len(row["candidates"])
        summary["pcm_quality_passed_candidates"] += sum("score" in candidate for candidate in row["candidates"])
        summary["guard_passed_candidates"] += sum(
            candidate.get("context_overlap_rejected", candidate.get("overlap_rejected")) is False
            and not candidate.get("speaker_turn_rejected") for candidate in row["candidates"]
        )
        for phase in ("before", "after"):
            selected = row[phase]
            category = selected["reference"] if selected else None
            if selected and category not in ("mixed", "solo"):
                category = "other"
            summary[f"{phase}_selected"] += selected is not None
            for kind in ("mixed", "solo", "other"):
                summary[f"{phase}_{kind}_selected"] += kind == category
    return dict(summary)


def evaluate_selection(manifest_path, probes_path, detector, compare_context=False):
    manifest, fingerprint = read_manifest(manifest_path)
    raw = probes_path.read_bytes()
    probes = json.loads(raw)
    require(probes["version"] == 1 and probes["manifest_sha256"] == fingerprint, "实际候选与当前验收清单不一致。")
    cases = {case["id"]: case for case in manifest["cases"]}
    require(bool(probes["cases"]) and probes["cases"].keys() <= cases.keys(), "候选缺少验收清单中的样本编号。")
    rows = []
    for key, speakers in sorted(probes["cases"].items()):
        case = cases[key]
        pcm, _ = load_audio(manifest_path.parent, case)
        for label, probes_for_label in sorted(speakers.items()):
            candidates = [assess_candidate(probe, case, pcm, detector) for probe in probes_for_label or []]
            eligible = [candidate for candidate in candidates if "score" in candidate]
            if compare_context:
                for candidate in eligible:
                    lo, hi = (candidate[key] * SAMPLE_RATE // 1000 for key in ("start_ms", "end_ms"))
                    overlap, turn_frames = detector.probe_activity(pcm, lo, hi)
                    candidate["context_overlap_rejected"] = overlap
                    candidate["speaker_turn_rejected"] = turn_frames >= MIN_SPEAKER_TURN_FRAMES
                eligible = [candidate for candidate in eligible if not candidate["speaker_turn_rejected"]]
                before_guard = [candidate for candidate in eligible if not candidate["overlap_rejected"]]
                guarded = [candidate for candidate in eligible if not candidate["context_overlap_rejected"]]
            else:
                before_guard = eligible
                guarded = [candidate for candidate in eligible if not candidate["overlap_rejected"]]
            before = max(before_guard, key=lambda row: row["score"], default=None)
            after = max(guarded, key=lambda row: row["score"], default=None)
            rows.append({"id": key, "device": case["device"], "scene": case["scene"], "local_label": label,
                         "before": before, "after": after, "candidates": candidates})
    scenes = sorted({row["scene"] for row in rows})
    return {"version": 1, "dataset": manifest["dataset"], "dataset_revision": manifest["dataset_revision"],
            "manifest_sha256": fingerprint, "model_sha256": MODEL_SHA256, "asr_model": probes["asr_model"],
            "observed_probes_sha256": hashlib.sha256(raw).hexdigest(), "recordings": len(probes["cases"]),
            "summary": selection_counts(rows), "by_scene": {scene: selection_counts([row for row in rows if row["scene"] == scene]) for scene in scenes},
            **({"comparison": "short_probe_vs_context_with_same_turn_guard"} if compare_context else {}),
            "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model-file", required=True, type=Path)
    parser.add_argument("--observed-probes", type=Path, help="Recorder 输出的候选区间。提供后比较加重叠检查前后的选段结果。")
    parser.add_argument("--compare-context", action="store_true", help="比较等长原候选在裁剪后和原录音上下文中的重叠检测。")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    detector = SpeakerOverlapDetector(args.model_file)
    if args.observed_probes:
        report = evaluate_selection(args.manifest, args.observed_probes, detector, args.compare_context)
    else:
        report = evaluate(args.manifest, detector, args.compare_context)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
