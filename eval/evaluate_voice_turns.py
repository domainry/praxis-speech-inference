"""Evaluate whether Pyannote distinguishes consecutive speakers in voice samples."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

from evaluate_recordings import require
from evaluate_voice_overlap import assess_candidate, load_audio, read_manifest, reference_class
from evaluate_voice_trim import exclusive_intervals
from speaker_overlap import MODEL_SHA256, SpeakerOverlapDetector


SAMPLES_PER_MS = 16
CLIP_MS = 3000
PREFIX_MS = (250, 500, 1000)
WINDOWS_PER_GROUP = 12
EVIDENCE_FRAMES = (6, 9, 12, 15, 18, 24, 36)
MODES = ("probe", "context", "both")


def speaker_evidence(detector, pcm, start_ms, end_ms):
    start, end = start_ms * SAMPLES_PER_MS, end_ms * SAMPLES_PER_MS
    probe_frames = detector.speaker_turn_frames(pcm[start:end], 0, end - start)
    context_frames = detector.speaker_turn_frames(pcm, start, end)
    return {"probe": probe_frames, "context": context_frames, "both": min(probe_frames, context_frames)}


def solo_runs(segments):
    runs = []
    for start, end, speaker in exclusive_intervals(segments):
        if runs and runs[-1][1] == start and runs[-1][2] == speaker:
            start = runs.pop()[0]
        runs.append((start, end, speaker))
    return runs


def reference_windows(case, duration):
    runs = solo_runs(case["segments"])
    groups = defaultdict(set)
    for start, end, _ in runs:
        for begin in range(start, min(end, duration) - CLIP_MS + 1, CLIP_MS):
            groups["solo"].add((begin, begin + CLIP_MS))
    for left, right in pairwise(runs):
        if left[2] == right[2] or not 0 <= right[0] - left[1] <= 650:
            continue
        for prefix in PREFIX_MS:
            begin = left[1] - prefix
            finish = begin + CLIP_MS
            if left[0] <= begin and right[0] + 1000 <= finish <= min(right[1], duration):
                kind, _ = reference_class(case["segments"], begin, finish)
                if kind == "turns_or_silence":
                    groups[f"turn_{prefix}ms"].add((begin, finish))
    for kind, windows in sorted(groups.items()):
        ranked = sorted(windows, key=lambda span: hashlib.sha256(f"{case['id']}:{span[0]}:{span[1]}".encode()).digest())
        for start, end in ranked[:WINDOWS_PER_GROUP]:
            yield kind, start, end


def score(manifest_path, detector):
    manifest, digest = read_manifest(manifest_path)
    windows = []
    for case in manifest["cases"]:
        pcm, duration = load_audio(manifest_path.parent, case)
        for kind, start, end in reference_windows(case, duration):
            baseline = assess_candidate({"start_ms": start, "end_ms": end}, case, pcm, detector)
            row = {"id": case["id"], "kind": kind, "start_ms": start, "end_ms": end,
                   "baseline_passed": baseline.get("overlap_rejected") is False}
            if quality_error := baseline.get("quality_error"):
                row["pcm_rejection"] = quality_error
                row["overlap_only_passed"] = not detector.has_overlap(pcm[start * SAMPLES_PER_MS:end * SAMPLES_PER_MS])
            else:
                row["overlap_only_passed"] = row["baseline_passed"]
            if row["overlap_only_passed"]:
                row["evidence_frames"] = speaker_evidence(detector, pcm, start, end)
            windows.append(row)
    return {"version": 1, "dataset": manifest["dataset"], "dataset_revision": manifest["dataset_revision"],
            "manifest_sha256": digest, "model_sha256": MODEL_SHA256, "recordings": len(manifest["cases"]), "windows": windows}


def counts(windows, rule):
    groups = {}
    for row in windows:
        group = groups.setdefault(row["kind"], Counter(total=0, pcm_rejected=0, baseline_passed=0, additional_rejections=0,
                                                      overlap_only_passed=0, overlap_only_additional_rejections=0))
        group["total"] += 1
        group["pcm_rejected"] += "pcm_rejection" in row
        rejected = False
        if row["overlap_only_passed"]:
            group["overlap_only_passed"] += 1
            rejected = bool(rule and row["evidence_frames"][rule["mode"]] >= rule["minimum_frames"])
            group["overlap_only_additional_rejections"] += rejected
        if row["baseline_passed"]:
            group["baseline_passed"] += 1
            group["additional_rejections"] += rejected
    return groups


def choose_rule(windows):
    eligible = []
    for mode in MODES:
        for frames in EVIDENCE_FRAMES:
            rule = {"mode": mode, "minimum_frames": frames}
            values = counts(windows, rule)
            solo = values.get("solo", {})
            if solo.get("baseline_passed", 0) and not solo["additional_rejections"]:
                improvement = sum(group["additional_rejections"] for name, group in values.items() if name.startswith("turn_"))
                if improvement:
                    eligible.append((improvement, frames, rule))
    return max(eligible, key=lambda score: (score[0], score[1]))[2] if eligible else None


def score_candidates(manifest_path, observed_path, detector, rule):
    manifest, digest = read_manifest(manifest_path)
    observed_raw = observed_path.read_bytes()
    observed = json.loads(observed_raw)
    cases = {row["id"]: row for row in manifest["cases"]}
    groups = observed["cases"]
    require(observed["version"] == 1 and groups and groups.keys() <= cases.keys() and
            observed.get("manifest_sha256", digest) == digest, "系统候选与录音清单不一致。")
    summary = {"baseline": Counter(), "voice_turn_guard": Counter()}
    decisions = []
    for key, speakers in sorted(groups.items()):
        case = cases[key]
        pcm, _ = load_audio(manifest_path.parent, case)
        for speaker, candidates in sorted(speakers.items()):
            measurements, guarded = [], []
            for probe in candidates or []:
                candidate = assess_candidate(probe, case, pcm, detector)
                if candidate.get("overlap_rejected") is not False:
                    continue
                start, end = candidate["start_ms"], candidate["end_ms"]
                measurements.append(candidate)
                if rule and speaker_evidence(detector, pcm, start, end)[rule["mode"]] >= rule["minimum_frames"]:
                    continue
                guarded.append(candidate)
            row = {"id": key, "speaker": speaker, "device": case["device"]}
            for name, pool in (("baseline", measurements), ("voice_turn_guard", guarded)):
                selected = max(pool, key=lambda choice: choice["score"], default=None)
                summary[name][selected["reference"] if selected else "no_candidate"] += 1
                row[name] = selected
            decisions.append(row)
    return {"version": 1, "dataset": manifest["dataset"], "dataset_revision": manifest["dataset_revision"],
            "manifest_sha256": digest, "model_sha256": MODEL_SHA256, "recordings": len(groups),
            "observed_probes_sha256": hashlib.sha256(observed_raw).hexdigest(), "rule": rule,
            "summary": summary, "cases": decisions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "model-file", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--dev-report", type=Path)
    parser.add_argument("--observed", type=Path, help="按冻结条件重排系统当前选段。")
    args = parser.parse_args()
    detector = SpeakerOverlapDetector(args.model_file)
    if args.dev_report is None:
        require(args.observed is None, "系统选段复测需要开发组报告。")
        report = score(args.manifest, detector)
        require(report["dataset"] == "AMI voice turns DEV", "只在开发组选择换人检测条件。")
        rule = choose_rule(report["windows"])
    else:
        raw = args.dev_report.read_bytes()
        dev = json.loads(raw)
        require(dev["dataset"] == "AMI voice turns DEV" and dev["model_sha256"] == MODEL_SHA256, "换人检测开发组报告无效。")
        rule = dev["rule"]
        require(rule is None or (rule["mode"] in MODES and rule["minimum_frames"] in EVIDENCE_FRAMES), "开发组条件无效。")
        if args.observed:
            report = score_candidates(args.manifest, args.observed, detector, rule)
        else:
            report = score(args.manifest, detector)
            require(report["dataset"] == "AMI voice turns holdout" and dev["dataset_revision"] == report["dataset_revision"]
                    and {row["id"] for row in dev["windows"]}.isdisjoint(row["id"] for row in report["windows"]),
                    "复测需要同版本数据与互不重复的录音。")
        report["dev_report_sha256"] = hashlib.sha256(raw).hexdigest()
    report["rule"] = rule
    if args.observed is None:
        report["summary"] = counts(report["windows"], rule)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("recordings", "rule", "summary")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
