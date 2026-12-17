"""Measure CAM++ agreement between Recorder's selected probes and independent reference utterances."""

import argparse
import hashlib
import io
import json
import re
import wave
from collections import Counter, defaultdict
from pathlib import Path

from calibrate_voiceprints import MAX_CLIPS, MAX_VOICE_PROBES, MIN_SAMPLE_MS, RATE, extract
from evaluate_recordings import interval, require
from evaluate_voice_overlap import load_audio, read_manifest, reference_class
from evaluate_voice_trim import exclusive_intervals
from speaker_overlap import voice_context
from voice_match import cosine_scores
from voiceprint import GUARDED_QUALITY_VERSION, MAX_SAMPLE_SECONDS, QUIET_NATIVE_VERSION_PREFIX


OUTCOMES = ("same", "different", "mixed", "other")
THRESHOLDS = tuple(step / 20 for step in range(-20, 21))


def read_json(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def read_references(path, manifest_digest, observed, cases):
    catalog, digest = read_json(path)
    require(catalog["version"] == 1 and catalog["manifest_sha256"] == manifest_digest,
            "声纹参考与录音清单不一致。")
    per_recording = defaultdict(list)
    pairs = set()
    for row in catalog["pairs"]:
        clip, speaker, reference = row["recording"], row["speaker"], row["reference"]
        pair = (clip, speaker, reference)
        require(clip in observed and reference in catalog["references"] and pair not in pairs and
                speaker in {segment["speaker"] for segment in cases[clip]["segments"]}, "声纹参考关联无效或重复。")
        pairs.add(pair)
        per_recording[clip].append((speaker, reference))
    require(bool(pairs), "缺少独立参考音频。")
    return catalog["references"], per_recording, digest


def reference_wav(base, item):
    path = (base / item["wav"]).resolve()
    require(path.is_relative_to(base.resolve()), "参考音频须位于清单目录内。")
    with path.open("rb") as source:
        require(hashlib.file_digest(source, "sha256").hexdigest() == item["sha256"], "参考音频 SHA-256 不一致。")
        source.seek(0)
        with wave.open(source, "rb") as audio:
            require((audio.getframerate(), audio.getsampwidth(), audio.getnchannels(), audio.getcomptype()) ==
                    (RATE, 2, 1, "NONE"), "需要 16 kHz、单声道、16 bit PCM WAV。")
            frames = min(audio.getnframes(), MAX_SAMPLE_SECONDS * RATE)
            pcm = audio.readframes(frames)
            require(len(pcm) == 2 * frames, "参考音频不完整。")
    return pcm


def outcome(segments, start, end, confirmed_speaker):
    category, _ = reference_class(segments, start, end)
    if category == "mixed":
        return "mixed"
    if category == "solo":
        actual = next(row["speaker"] for row in segments if row["start_ms"] < end and start < row["end_ms"])
        return "same" if actual == confirmed_speaker else "different"
    return "other"


def independent_utterance(timeline, segments, speaker, start, end):
    for row in timeline:
        begin, finish = row["start_ms"], row["end_ms"]
        if row["speaker"] == speaker and MIN_SAMPLE_MS <= finish - begin <= MAX_SAMPLE_SECONDS * 1000:
            if (finish <= start or end <= begin) and reference_class(segments, begin, finish)[0] == "solo":
                return True
    return False


def control_windows(segments):
    longest = {}
    run = None
    for start, end, speaker in exclusive_intervals(segments):
        if run and run[1] == start and run[2] == speaker:
            start = run[0]
        run = (start, end, speaker)
        end = min(end, start + MAX_SAMPLE_SECONDS * 1000)
        previous = longest.get(speaker)
        if end - start >= MIN_SAMPLE_MS and (previous is None or end - start > previous[1] - previous[0]):
            longest[speaker] = (start, end)
    return longest


def collect(manifest_path, observed_path, reference_path):
    manifest, digest = read_manifest(manifest_path)
    observations, observations_digest = read_json(observed_path)
    cases = {case["id"]: case for case in manifest["cases"]}
    observed = observations["cases"]
    timelines = observations.get("timelines")
    require(observations["version"] == 1 and observed and observed.keys() <= cases.keys() and
            observations.get("manifest_sha256", digest) == digest and
            (timelines is None or timelines.keys() == observed.keys()), "候选片段与录音清单不一致。")
    catalog, per_recording, references_digest = read_references(reference_path, digest, observed, cases)
    model = None

    def measure(pcm, probe=None):
        nonlocal model
        if len(pcm) * 1000 < MIN_SAMPLE_MS * RATE * 2:
            return None
        stream = io.BytesIO()
        with wave.open(stream, "wb") as writer:
            writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            writer.writeframes(pcm)
        score = extract(stream.getvalue(), probe)
        if score is not None:
            version = score[0]
            quality = version[2]
            supported = quality == GUARDED_QUALITY_VERSION or re.fullmatch(QUIET_NATIVE_VERSION_PREFIX + r"[0-9a-f]{32}", quality)
            require(supported and (model is None or version == model), "推理模型或重叠检测版本不一致。")
            model = version
        return score

    counts = Counter()
    reference_cache = {}
    rows, controls = [], []

    def pair_scores(case, start, end, vector, sample_digest):
        clip = case["id"]
        for speaker, reference in per_recording[clip]:
            if reference not in reference_cache:
                pcm = reference_wav(reference_path.parent, catalog[reference])
                reference_cache[reference] = (measure(pcm), hashlib.sha256(pcm).digest())
            measurement, reference_digest = reference_cache[reference]
            similarity = None
            if measurement is not None:
                require(sample_digest != reference_digest, "声纹参考与选中片段的 PCM 内容相同。")
                similarity, = cosine_scores({"version": 1, "probe": vector, "references": [measurement[2]]})["scores"]
            yield {"recording": clip, "start_ms": start, "end_ms": end,
                   "reference": reference, "device": case["device"], "similarity": similarity,
                   "expected": outcome(case["segments"], start, end, speaker)}

    for clip, local_speakers in sorted(observed.items()):
        case = cases[clip]
        audio, duration = load_audio(manifest_path.parent, case)
        for local_speaker, probes in sorted(local_speakers.items()):
            counts["local_speakers"] += 1
            best = None
            require(len(probes or []) <= MAX_VOICE_PROBES, "系统候选片段超过上限。")
            for index, probe in enumerate(probes or []):
                if index == MAX_CLIPS and best is not None:
                    break
                start, end = probe["start_ms"], probe["end_ms"]
                require(interval(start, end, duration + 10) and end * (RATE // 1000) <= audio.size and
                        MIN_SAMPLE_MS <= end - start <= MAX_SAMPLE_SECONDS * 1000, "候选片段时间无效。")
                first, last = start * (RATE // 1000), end * (RATE // 1000)
                left, right = voice_context(audio.size, first, last)
                score = measure(audio[left:right].tobytes(), (first - left, last - left))
                if score is not None and (best is None or score[1] > best[0]):
                    best = (score[1], score[2], start, end, hashlib.sha256(audio[first:last].tobytes()).digest())
            if not best:
                continue
            _, vector, start, end, sample_digest = best
            counts["selected"] += 1
            category, _ = reference_class(case["segments"], start, end)
            counts[f"selected_{category}"] += 1
            if timelines is not None and independent_utterance(timelines[clip], case["segments"], local_speaker, start, end):
                counts["selected_with_disjoint_transcript_utterance"] += 1
            rows.extend({**pair, "local_speaker": local_speaker} for pair in pair_scores(case, start, end, vector, sample_digest))
        if not per_recording[clip]:
            continue
        for start, end in control_windows(case["segments"]).values():
            end = min(end, duration)
            pcm = audio[start * (RATE // 1000):end * (RATE // 1000)].tobytes()
            measurement = measure(pcm)
            if measurement is not None:
                controls.extend(pair_scores(case, start, end, measurement[2], hashlib.sha256(pcm).digest()))
    require(model is not None and rows, "没有可用于声学核验的候选与独立参考。")
    counts["reference_files_read"] = len(reference_cache)
    counts["reference_files_rejected"] = sum(score is None for score, _ in reference_cache.values())
    if timelines is not None:
        counts.setdefault("selected_with_disjoint_transcript_utterance", 0)
    return {"version": 1, "dataset": manifest["dataset"], "dataset_revision": manifest["dataset_revision"],
            "manifest_sha256": digest, "observed_probes_sha256": observations_digest, "references_sha256": references_digest,
            "asr_model": observations["asr_model"], "voice_model": list(model), "recordings": len(observed),
            "sessions": len({cases[clip]["session"] for clip in observed}), "coverage": dict(counts),
            "trials": rows, "control_trials": controls}


def totals(rows, threshold):
    groups = {group: Counter(total=0, reference_rejected=0, scored=0, accepted=0) for group in OUTCOMES}
    for row in rows:
        group = groups[row["expected"]]
        score = row["similarity"]
        group["total"] += 1
        if score is None:
            group["reference_rejected"] += 1
        else:
            group["scored"] += 1
            group["accepted"] += threshold is not None and score >= threshold
    return {name: {**counts, "accepted": counts["accepted"] if threshold is not None else None}
            for name, counts in groups.items()}


def choose_threshold(rows):
    counts = totals(rows, None)
    if not all(counts[group]["scored"] for group in ("same", "different")):
        return None
    for threshold in THRESHOLDS:
        groups = totals(rows, threshold)
        if groups["same"]["accepted"] and not groups["different"]["accepted"]:
            return threshold
    return None


def evaluate(args):
    report = collect(args.manifest, args.observed, args.references)
    if args.dev_report is None:
        require(report["dataset"].split()[:2] == ["REAL-T", "DEV"], "仅可在 REAL-T DEV 选择诊断阈值。")
        threshold = choose_threshold(report["control_trials"])
    else:
        dev, digest = read_json(args.dev_report)
        require(report["dataset"].split()[:2] in (["REAL-T", "EVAL1"], ["REAL-T", "EVAL2"]) and
                dev["dataset"].split()[:2] == ["REAL-T", "DEV"] and dev["version"] == 1 and
                dev["dataset_revision"] == report["dataset_revision"] and
                dev["voice_model"] == report["voice_model"] and dev["asr_model"] == report["asr_model"],
                "独立复测需要同版本数据与模型的 REAL-T DEV 报告。")
        threshold = dev["threshold"]
        require(threshold is None or threshold in THRESHOLDS, "DEV 报告中的诊断阈值无效。")
        report["dev_report_sha256"] = digest
    report["threshold"] = threshold
    report["threshold_grid"] = list(THRESHOLDS)
    report["summary"] = totals(report["trials"], threshold)
    report["controls_summary"] = totals(report["control_trials"], threshold)
    by_device = defaultdict(list)
    for row in report["trials"]:
        by_device[row["device"]].append(row)
    report["by_device"] = {device: totals(rows, threshold) for device, rows in sorted(by_device.items())}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "observed", "references", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--dev-report", type=Path, help="在 EVAL1 或 EVAL2 复用 DEV 报告的诊断阈值。")
    args = parser.parse_args()
    report = evaluate(args)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("threshold", "coverage", "summary", "controls_summary")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
