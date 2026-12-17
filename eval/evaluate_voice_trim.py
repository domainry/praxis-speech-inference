"""Prepare recorded timelines and score source-preserving voice probe trimming."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from calibrate_voiceprints import extract_with_outcome, read_contextual_probes
from compare_voice_overlap import predicts_overlap, read_prediction
from evaluate_recordings import interval, require
from evaluate_voice_overlap import assess_candidate, load_audio, read_manifest, reference_class
from native_diarization import NativeSpeakerDiarizer
from speaker_overlap import SpeakerOverlapDetector, speech_ranges, voice_context
from speaker_tracks import exclusive_intervals
from voiceprint import MAX_SAMPLE_SECONDS, MIN_SAMPLE_MS, MIN_VOICED_MS, SAMPLE_RATE, voiceprint_configuration


CATEGORIES = ("mixed", "solo_same", "solo_wrong", "solo_unanchored", "other")


def read_observations(path, manifest):
    observed = json.loads(path.read_bytes())
    cases = {case["id"]: case for case in manifest["cases"]}
    require(observed["version"] == 1 and observed["cases"] and
            observed["cases"].keys() == observed["timelines"].keys() <= cases.keys(), "转录时间轴与候选片段不一致。")
    return observed, cases


def prepare(manifest_path, observed_path, activity_path):
    manifest, _ = read_manifest(manifest_path)
    observed, cases = read_observations(observed_path, manifest)
    snapshot = {}
    for clip, probes in observed["cases"].items():
        pcm, _ = load_audio(manifest_path.parent, cases[clip])
        duration = len(pcm) // 16
        activity = read_prediction(activity_path / f"{clip}.json")
        for span in activity:
            span["end_ms"] = min(span["end_ms"], duration)
        snapshot[clip] = {"duration_ms": duration, "transcript": observed["timelines"][clip],
                          "activity": activity, "probes": probes}
    return snapshot


def expected_reference(transcript, reference, label, parent):
    votes = Counter()
    references = list(exclusive_intervals(reference))
    for start, end, speaker in exclusive_intervals(transcript):
        if speaker != label:
            continue
        for ref_start, ref_end, ref_speaker in references:
            begin, finish = max(start, ref_start), min(end, ref_end)
            if finish <= begin:
                continue
            excluded = max(0, min(finish, parent["end_ms"]) - max(begin, parent["start_ms"]))
            votes[ref_speaker] += finish - begin - excluded
    if not votes:
        return None
    winner, duration = votes.most_common(1)[0]
    other = max((count for speaker, count in votes.items() if speaker != winner), default=0)
    return winner if duration >= MIN_VOICED_MS and other <= duration // 2 else None


def reference_outcome(item, snapshot, case, label, parent):
    if item["reference"] == "mixed":
        return "mixed"
    if item["reference"] != "solo":
        return "other"
    expected = expected_reference(snapshot["transcript"], case["segments"], label, parent)
    if expected is None:
        return "solo_unanchored"
    start, end = item["start_ms"], item["end_ms"]
    actual, = {row["speaker"] for row in case["segments"] if row["start_ms"] < end and start < row["end_ms"]}
    return "solo_same" if actual == expected else "solo_wrong"


def candidate_scores(probes, case, pcm, detector):
    scored = [assess_candidate(probe, case, pcm, detector) for probe in probes]
    return [probe for probe in scored if "score" in probe]


def evaluate(manifest_path, snapshot_path, trim_path, detector):
    manifest, fingerprint = read_manifest(manifest_path)
    snapshots = json.loads(snapshot_path.read_bytes())
    trimmed = json.loads(trim_path.read_bytes())
    cases = {case["id"]: case for case in manifest["cases"]}
    require(snapshots and snapshots.keys() == trimmed.keys() <= cases.keys(), "裁切结果与录音清单不一致。")
    results = []
    for clip, snapshot in sorted(snapshots.items()):
        case = cases[clip]
        pcm, _ = load_audio(manifest_path.parent, case)
        require(trimmed[clip].keys() == snapshot["probes"].keys(), "裁切结果的说话人编号不一致。")
        for label, probes in sorted(snapshot["probes"].items()):
            original = candidate_scores(probes or [], case, pcm, detector)
            cropped = candidate_scores(trimmed[clip][label] or [], case, pcm, detector)
            modes = {
                "whole_pyannote": [probe for probe in original if not probe["overlap_rejected"]],
                "whole_context": [probe for probe in original if not predicts_overlap(snapshot["activity"], probe["start_ms"], probe["end_ms"])],
                "trim_context": cropped,
                "trim_with_pyannote": [probe for probe in cropped if not probe["overlap_rejected"]],
            }
            selected = {}
            for name, eligible in modes.items():
                best = max(eligible, key=lambda probe: probe["score"], default=None)
                if best is None:
                    selected[name] = None
                    continue
                begin, end = best["start_ms"], best["end_ms"]
                require(interval(begin, end, snapshot["duration_ms"]), "样本窗口超出原录音。")
                parent = next((probe for probe in probes if probe["start_ms"] <= begin and end <= probe["end_ms"]), None)
                require(parent is not None, "裁切片段必须包含在同一说话人的原候选区间内。")
                selected[name] = {**best, "outcome": reference_outcome(best, snapshot, case, label, parent)}
            results.append({"id": clip, "session": case["session"], "speaker": label,
                            "original_probes": len(probes or []), "trimmed_probes": len(trimmed[clip][label] or []),
                            "selection": selected})
    totals = defaultdict(Counter)
    for row in results:
        for mode, item in row["selection"].items():
            totals[mode][item["outcome"] if item else "no_candidate"] += 1
    fields = ("no_candidate", *CATEGORIES)
    summary = {mode: {key: value[key] for key in fields} for mode, value in totals.items()}
    return {"version": 1, "dataset": manifest["dataset"], "dataset_revision": manifest["dataset_revision"],
            "manifest_sha256": fingerprint, "snapshot_sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
            "trim_sha256": hashlib.sha256(trim_path.read_bytes()).hexdigest(), "recordings": len(snapshots),
            "sessions": len({case["session"] for key, case in cases.items() if key in snapshots}),
            "speaker_groups": len(results), "summary": summary, "cases": results}


def evaluate_live(manifest_path, snapshot_path, baseline_path, trim_path):
    manifest, fingerprint = read_manifest(manifest_path)
    snapshots = json.loads(snapshot_path.read_bytes())
    baseline = json.loads(baseline_path.read_bytes())
    trimmed = json.loads(trim_path.read_bytes())
    cases = {case["id"]: case for case in manifest["cases"]}
    require(snapshots and snapshots.keys() == baseline.keys() == trimmed.keys() <= cases.keys(),
            "两轮裁切结果必须使用同一份录音时间轴。")
    results, summary = [], defaultdict(Counter)
    run_version = None
    total_requests = 0
    for clip, snapshot in sorted(snapshots.items()):
        case = cases[clip]
        pcm, _ = load_audio(manifest_path.parent, case)
        duration = len(pcm) * 1000 // SAMPLE_RATE
        require(snapshot["duration_ms"] == duration and
                baseline[clip].keys() == trimmed[clip].keys() == snapshot["probes"].keys(),
                "录音时长或说话人编号与冻结时间轴不一致。")
        assessments = {}

        def assessment(bounds):
            nonlocal run_version, total_requests
            if bounds not in assessments:
                pcm, = read_contextual_probes(manifest_path.parent / case["wav"], [bounds])
                result = extract_with_outcome(pcm.wav, pcm.bounds)
                require(run_version in (None, result.version), "一轮复测只能使用同一套声纹和质量规则版本。")
                run_version = result.version
                assessments[bounds] = result
                total_requests += 1
            return assessments[bounds]

        for label, originals in sorted(snapshot["probes"].items()):
            originals = originals or []
            original_bounds = [(probe["start_ms"], probe["end_ms"]) for probe in originals]
            for start, end in original_bounds:
                require(interval(start, end, duration) and MIN_SAMPLE_MS <= end - start <= MAX_SAMPLE_SECONDS * 1000,
                        "原声纹候选区间无效。")
            complete = {bounds: assessment(bounds) for bounds in original_bounds}
            original = live_voice_selection([(bounds, probe) for bounds, probe in zip(original_bounds, originals)],
                                            complete, snapshot, case, label)
            selections = {"original": original}
            attempted = {}
            for mode, candidates in (("recording_anchor_fallback", baseline[clip][label]),
                                     ("independent_anchor_fallback", trimmed[clip][label])):
                eligible = []
                for probe in candidates or []:
                    start, end = probe["start_ms"], probe["end_ms"]
                    parents = [parent for parent in originals if parent["start_ms"] <= start < end <= parent["end_ms"]]
                    require(interval(start, end, duration) and end - start >= MIN_SAMPLE_MS and parents,
                            "裁切片段必须完整位于原候选内。")
                    if (start, end) in complete:
                        continue
                    if original is None:
                        parent = next((p for p in parents if
                                       complete[p["start_ms"], p["end_ms"]].rejection == "voice_sample_overlap"), None)
                        if parent is not None:
                            eligible.append(((start, end), parent))
                            assessment((start, end))
                attempted[mode] = len(eligible)
                selections[mode] = original or live_voice_selection(eligible, assessments, snapshot, case, label)
            for mode, selected in selections.items():
                summary[mode][selected["outcome"] if selected else "no_candidate"] += 1
            results.append({"id":clip, "session":case["session"], "speaker":label, "source_sha256":case["source_sha256"],
                            "original_probes":[{"bounds_ms":bounds, "rejection":value.rejection}
                                               for bounds, value in complete.items()],
                            "trim_attempts":attempted, "selection":selections})
    require(run_version is not None, "冻结录音没有可复测的声纹候选。")
    outcomes = ("no_candidate", *CATEGORIES, "brief_overlap")
    return {"version":1, "dataset":manifest["dataset"], "dataset_revision":manifest["dataset_revision"],
            "manifest_sha256":fingerprint, "snapshot_sha256":hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
            "baseline_trim_sha256":hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
            "independent_trim_sha256":hashlib.sha256(trim_path.read_bytes()).hexdigest(),
            "recordings":len(snapshots), "speaker_groups":len(results), "inference_requests":total_requests,
            "inference":dict(zip(("model", "model_revision", "quality_version"), run_version, strict=True)),
            "summary":{mode:{key:values[key] for key in outcomes} for mode, values in summary.items()},
            "cases":results}


def live_voice_selection(candidates, assessments, snapshot, case, label):
    qualified = [item for item in candidates if assessments[item[0]].rejection is None]
    best = max(qualified, key=lambda item: (not assessments[item[0]].low_level, assessments[item[0]].weight), default=None)
    if best is None:
        return None
    (start, end), parent = best
    category, overlap = reference_class(case["segments"], start, end)
    source = {"start_ms":start, "end_ms":end, "reference":category}
    outcome = category if category == "brief_overlap" else reference_outcome(source, snapshot, case, label, parent)
    return {"bounds_ms":[start, end], "parent_ms":[parent["start_ms"], parent["end_ms"]],
            "reference_overlap_ms":overlap, "outcome":outcome}


def evaluate_boundaries(manifest_path, plan_path, detector, native):
    manifest, fingerprint = read_manifest(manifest_path)
    cases = {case["id"]: case for case in manifest["cases"]}
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    require(plan["manifest_sha256"] == fingerprint and plan["cases"], "边界复测清单与录音来源不一致。")
    samples_per_ms = SAMPLE_RATE // 1000
    rows = []
    configured = voiceprint_configuration(native)
    fields = ("model", "model_revision", "quality_version")
    version = tuple(configured[field] for field in fields)
    for item in plan["cases"]:
        case = cases[item["id"]]
        pcm, duration = load_audio(manifest_path.parent, case)
        start, end = item["transcript_ms"]
        extended = end - MIN_SAMPLE_MS
        require(interval(start, end, duration) and 0 <= extended < start <= extended + 100,
                "边界复测要求候选不足 2.2 秒，向前补足的范围不得超过 100 毫秒。")
        original, proposed = read_contextual_probes(manifest_path.parent / case["wav"], [(start, end), (extended, end)])
        before = extract_with_outcome(original.wav, original.bounds)
        after = extract_with_outcome(proposed.wav, proposed.bounds)
        require(before.version == after.version == version, "边界复测的本地模型与推理服务配置不一致。")
        left, right = voice_context(len(pcm), extended * samples_per_ms, end * samples_per_ms)
        begin, anchor, finish = (point * samples_per_ms - left for point in (extended, start, end))
        windows, _, _ = detector.inspect_probe(pcm[left:right], begin, finish)
        added_speech = sum(int((ends - starts).sum()) for starts, ends in speech_ranges(windows, begin, anchor))
        with tempfile.NamedTemporaryFile(suffix=".wav") as audio:
            audio.write(proposed.wav)
            audio.flush()
            tracks = native.activity(audio.name, round((right - left) / samples_per_ms))
            second_speaker, isolated, turn = native.voice_probe_scores(audio.name, begin, finish)
        anchored = any(a * samples_per_ms <= begin and b * samples_per_ms >= anchor + MIN_VOICED_MS * samples_per_ms
                       for a, b, _ in exclusive_intervals(tracks))
        category, overlap = reference_class(case["segments"], extended, end)
        rows.append({"id": case["id"], "source_sha256": case["source_sha256"], "transcript_ms": [start, end],
                     "extended_ms": [extended, end], "original_result": before.rejection or "accepted",
                     "extended_result": after.rejection or "accepted", "reference": category, "reference_overlap_ms": overlap,
                     "extra_pyannote_speech_ms": round(added_speech / samples_per_ms, 3), "native_contiguous_speaker": anchored,
                     "native_secondary_speaker_p200": second_speaker,
                     "corroborated_crop_overlap": isolated, "crop_turn": turn,
                     "accepted_by_extension_rule": after.rejection is None and anchored and added_speech * 2 >= anchor - begin})
    return {"version": 1, "manifest_sha256": fingerprint, "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
            "inference": dict(zip(fields, version, strict=True)),
            "tested": len(rows), "accepted": sum(row["accepted_by_extension_rule"] for row in rows),
            "accepted_with_annotated_overlap": sum(row["accepted_by_extension_rule"] and row["reference_overlap_ms"] > 0 for row in rows),
            "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "score", "score-live", "score-boundaries"):
        sub = subcommands.add_parser(command)
        sub.add_argument("--manifest", required=True, type=Path)
        sub.add_argument("--output", required=True, type=Path)
        if command == "prepare":
            sub.add_argument("--observed", required=True, type=Path)
            sub.add_argument("--activity", required=True, type=Path)
        elif command == "score":
            sub.add_argument("--snapshot", required=True, type=Path)
            sub.add_argument("--trimmed", required=True, type=Path)
            sub.add_argument("--pyannote-model", required=True, type=Path)
        elif command == "score-live":
            sub.add_argument("--snapshot", required=True, type=Path)
            sub.add_argument("--baseline-trimmed", required=True, type=Path)
            sub.add_argument("--trimmed", required=True, type=Path)
        else:
            sub.add_argument("--plan", required=True, type=Path)
            sub.add_argument("--pyannote-model", required=True, type=Path)
            sub.add_argument("--native-executable", required=True, type=Path)
            sub.add_argument("--native-model", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        output = prepare(args.manifest, args.observed, args.activity)
    elif args.command == "score":
        output = evaluate(args.manifest, args.snapshot, args.trimmed, SpeakerOverlapDetector(args.pyannote_model))
        print(json.dumps(output["summary"], ensure_ascii=False))
    elif args.command == "score-live":
        output = evaluate_live(args.manifest, args.snapshot, args.baseline_trimmed, args.trimmed)
        print(json.dumps(output["summary"], ensure_ascii=False))
    else:
        native = NativeSpeakerDiarizer(args.native_executable, args.native_model, "quiet_voice")
        try:
            output = evaluate_boundaries(args.manifest, args.plan, SpeakerOverlapDetector(args.pyannote_model), native)
        finally:
            native.close()
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
