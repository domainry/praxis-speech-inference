"""Score standalone diarization predictions on the Recorder overlap windows."""

import argparse
import hashlib
import json
import wave
from collections import defaultdict
from pathlib import Path

from evaluate_recordings import diarization, identifier, interval, require
from evaluate_voice_overlap import (
    MIN_REFERENCE_OVERLAP_MS, SAMPLE_RATE, counts, load_audio, longest_overlap, read_manifest, selection_counts,
)
from voiceprint import MIN_VOICED_MS
from speaker_tracks import parse_activity


def read_prediction(path):
    try:
        return parse_activity(json.loads(path.read_bytes()))
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"分离结果无效。文件 {path.name}") from exc


def clip_activity(spans, start, end):
    return [
        {"start_ms": max(start, row["start_ms"]) - start, "end_ms": min(end, row["end_ms"]) - start, "speaker": row["speaker"]}
        for row in spans if row["start_ms"] < end and row["end_ms"] > start
    ]


def predicts_overlap(spans, start, end):
    _, _, overlap = diarization(clip_activity(spans, start, end), [])
    return longest_overlap(overlap) >= MIN_REFERENCE_OVERLAP_MS


def has_solo_activity(spans, start, end):
    groups = defaultdict(list)
    for row in clip_activity(spans, start, end):
        groups[row["speaker"]].append(row)
    durations = sorted(diarization(group, [])[0]["reference_speaker_ms"] for group in groups.values())
    return bool(durations) and durations[-1] >= MIN_VOICED_MS and all(
        duration < MIN_REFERENCE_OVERLAP_MS for duration in durations[:-1]
    )


def summarize(rows, sessions):
    groups = defaultdict(list)
    for row in rows:
        groups[sessions[row["id"]]].append(row)
    return {"total": counts(rows), "by_session": {session: counts(group) for session, group in sorted(groups.items())}}


def matching_baseline(manifest_path, baseline_path):
    manifest, fingerprint = read_manifest(manifest_path)
    raw_baseline = baseline_path.read_bytes()
    baseline = json.loads(raw_baseline)
    require(baseline["version"] == 1 and baseline["manifest_sha256"] == fingerprint
            and baseline["minimum_reference_overlap_ms"] == MIN_REFERENCE_OVERLAP_MS, "基线与音频清单或重叠定义不一致。")
    cases = {row["id"]: row for row in manifest["cases"]}
    require(all(identifier(case) for case in cases), "录音编号格式无效。")
    rows = baseline["probes"]
    require({row["id"] for row in rows} == cases.keys(), "基线缺少样本。")
    require(len({(row["id"], row["start_ms"], row["end_ms"]) for row in rows}) == len(rows), "基线的候选窗口重复。")
    require(all(interval(row["start_ms"], row["end_ms"], cases[row["id"]]["duration_ms"]) for row in rows), "基线窗口超出录音时间。")
    return manifest, fingerprint, baseline, hashlib.sha256(raw_baseline).hexdigest()


def export_windows(manifest_path, baseline_path, directory):
    manifest, _, baseline, _ = matching_baseline(manifest_path, baseline_path)
    directory.mkdir(parents=True, exist_ok=True)
    scored = defaultdict(list)
    for row in baseline["probes"]:
        if row["reference"] in ("mixed", "solo"):
            scored[row["id"]].append(row)
    for case in manifest["cases"]:
        pcm, duration = load_audio(manifest_path.parent, case)
        for row in scored[case["id"]]:
            start, end = row["start_ms"], row["end_ms"]
            require(end <= duration, "音频长度比基线窗口短。")
            clip = pcm[start * SAMPLE_RATE // 1000:end * SAMPLE_RATE // 1000]
            path = directory / f"{case['id']}-{start:06d}.wav"
            with wave.open(str(path), "wb") as output:
                output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                output.writeframes(clip.tobytes())


def best_guarded_candidate(candidates):
    return max((candidate for candidate in candidates if candidate.get("overlap_rejected") is False),
               key=lambda candidate: candidate["score"], default=None)


def compare_selection(selection_path, fingerprint, context, require_solo=False):
    baseline = json.loads(selection_path.read_bytes())
    require(baseline["version"] == 1 and baseline["manifest_sha256"] == fingerprint, "实际选段报告与录音清单不一致。")
    result, solo_result = [], []
    for row in baseline["cases"]:
        candidates = []
        for candidate in row["candidates"]:
            if "score" in candidate:
                spans = context[row["id"]]
                rejected = predicts_overlap(spans, candidate["start_ms"], candidate["end_ms"])
                candidate = {**candidate, "overlap_rejected": rejected}
            candidates.append(candidate)
        result.append({**row, "candidates": candidates, "after": best_guarded_candidate(candidates)})
        if require_solo:
            guarded = []
            for candidate in candidates:
                if candidate.get("overlap_rejected") is False and not has_solo_activity(
                    context[row["id"]], candidate["start_ms"], candidate["end_ms"]
                ):
                    candidate = {**candidate, "overlap_rejected": True}
                guarded.append(candidate)
            solo_result.append({**row, "candidates": guarded, "after": best_guarded_candidate(guarded)})
    report = {"recordings": baseline["recordings"], "baseline": baseline["summary"],
              "native_context": selection_counts(result), "candidates": result}
    if require_solo:
        report["native_solo_activity"] = selection_counts(solo_result)
        report["solo_activity_candidates"] = solo_result
    return report


def compare(manifest_path, baseline_path, short_dir, context_dir, model_path, selection_path=None, require_solo=False):
    manifest, fingerprint, baseline, baseline_hash = matching_baseline(manifest_path, baseline_path)
    cases = {row["id"]: row for row in manifest["cases"]}
    rows = baseline["probes"]
    context = {case: read_prediction(context_dir / f"{case}.json") for case in cases}
    short_results, context_results, decisions = [], [], []
    for row in rows:
        case_id, start, end = (row[field] for field in ("id", "start_ms", "end_ms"))
        short_overlap = context_overlap = None
        if row["reference"] in ("mixed", "solo"):
            short_spans = read_prediction(short_dir / f"{case_id}-{start:06d}.json")
            short_overlap = predicts_overlap(short_spans, 0, end - start)
            context_overlap = predicts_overlap(context[case_id], start, end)
        short_results.append({**row, "rejected_for_overlap": short_overlap})
        context_results.append({**row, "rejected_for_overlap": context_overlap})
        decisions.append({**row, "native_short_rejected": short_overlap, "native_context_rejected": context_overlap})
    sessions = {case: row["session"] for case, row in cases.items()}
    with model_path.open("rb") as model:
        model_hash = hashlib.file_digest(model, "sha256").hexdigest()
    result = {
        "version": 1, "dataset": manifest["dataset"], "dataset_revision": manifest["dataset_revision"],
        "manifest_sha256": fingerprint, "baseline_report_sha256": baseline_hash,
        "baseline_model_sha256": baseline["model_sha256"], "native_model_sha256": model_hash,
        "minimum_reference_overlap_ms": MIN_REFERENCE_OVERLAP_MS, "recordings": len(cases), "sessions": len(set(sessions.values())),
        "baseline_short": summarize(rows, sessions), "native_short": summarize(short_results, sessions),
        "native_context": summarize(context_results, sessions), "probes": decisions,
    }
    if selection_path:
        result["selection"] = compare_selection(selection_path, fingerprint, context, require_solo)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--export-windows", type=Path, help="导出有明确参考类别的固定 WAV 窗口。")
    parser.add_argument("--native-short", type=Path)
    parser.add_argument("--native-context", type=Path)
    parser.add_argument("--native-model", type=Path)
    parser.add_argument("--selection-baseline", type=Path, help="在同一组实际候选上比较选段。")
    parser.add_argument("--require-solo", action="store_true", help="在开发集上试验确认只有一位发言人的规则。")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.export_windows:
        export_windows(args.manifest, args.baseline, args.export_windows)
        return
    if not all((args.native_short, args.native_context, args.native_model, args.output)):
        parser.error("评分需要 --native-short、--native-context、--native-model 和 --output。")
    if args.require_solo and args.selection_baseline is None:
        parser.error("单人活动实验需要 --selection-baseline。")
    report = compare(args.manifest, args.baseline, args.native_short, args.native_context, args.native_model,
                     args.selection_baseline, args.require_solo)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key]["total"] for key in ("baseline_short", "native_short", "native_context")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
