"""Compare additive overlap rules without changing the voiceprint service."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from evaluate_recordings import interval, require
from evaluate_voice_overlap import (
    MIN_PROBE_MS,
    MIN_REFERENCE_OVERLAP_MS,
    SAMPLE_RATE,
    WINDOW_MS,
    load_audio,
    read_manifest,
    reference_class,
)
from speaker_overlap import (
    FIRST_FRAME_CENTER,
    FRAME_SHIFT_SAMPLES,
    MIN_OVERLAP_FRAMES,
    MIN_SPEAKER_TURN_FRAMES,
    MODEL_SHA256,
    WINDOW_SAMPLES,
    SpeakerOverlapDetector,
    longest_run,
    speaker_activity,
    voice_context,
)
from voiceprint import MAX_SAMPLE_SECONDS, SampleRejected, pcm_quality

BASELINE = (None, 0)
ARGMAX_QUALITY_VERSION = "pyannote-segmentation-3.0-context-v2"
THRESHOLDS = (0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40)
DEVELOPMENT_RULES = (BASELINE, *((threshold, 0) for threshold in THRESHOLDS),
                     (None, 1), (None, 2), (0.50, 1), (0.50, 2))
# Frozen after DEV and before evaluating the two independent sets.
HOLDOUT_RULES = (BASELINE, (0.50, 0), (0.40, 0), (None, 2), (0.50, 2))
SPLITS = {
    "dev": ("real-overlap-dev/manifest.json", "real-overlap-dev/observed-probes.json"),
    "eval1": ("voice-trim-eval1/manifest.json", "overlap-context/eval1-observed-probes.json"),
    "eval2": ("real-overlap/manifest.json", "real-overlap/observed-probes.json"),
}


def rule_key(rule):
    threshold, gap = rule
    key = "argmax" if threshold is None else f"argmax_or_p{threshold:.2f}"
    return f"{key}_bridge{gap}" if gap else key


def enough_overlap(mask, gap):
    if not gap:
        return longest_run(mask) >= MIN_OVERLAP_FRAMES

    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    positives = 0
    previous_end = -gap - 1
    for start, end in zip(edges[::2], edges[1::2]):
        if start - previous_end > gap:
            positives = 0
        positives += end - start
        if positives >= MIN_OVERLAP_FRAMES:
            return True
        previous_end = end
    return False


def predictions(detector, pcm, offset, cache):
    if offset not in cache:
        clip = pcm[offset:offset + WINDOW_SAMPLES]
        audio = np.zeros((1, 1, WINDOW_SAMPLES), dtype=np.float32)
        audio[0, 0, :clip.size] = clip / 32768.0
        (scores,) = detector.session.run(["y"], {"x": audio})
        require(scores.shape == (1, 589, 7) and np.isfinite(scores).all(), "Invalid segmentation output.")
        probabilities = np.exp(scores[0])
        require(np.max(np.abs(probabilities.sum(axis=-1) - 1)) < 1e-5, "Expected normalized log probabilities.")
        centers = offset + np.arange(scores.shape[1]) * FRAME_SHIFT_SAMPLES + FIRST_FRAME_CENTER
        valid = centers < offset + clip.size
        cache[offset] = centers[valid], scores[0, valid].argmax(axis=-1), probabilities[valid, 4:].sum(axis=-1)
    return cache[offset]


def assess(detector, pcm, start_ms, end_ms, cache, rules):
    start, end = (ms * SAMPLE_RATE // 1000 for ms in (start_ms, end_ms))
    left, _ = voice_context(pcm.size, start, end)
    offsets = (start, end - WINDOW_SAMPLES) if end - start > WINDOW_SAMPLES else (left,)
    windows = []
    for offset in offsets:
        centers, labels, probability = predictions(detector, pcm, offset, cache)
        active = (start <= centers) & (centers < end)
        windows.append((labels[active], probability[active]))
    overlap, turns = speaker_activity(labels for labels, _ in windows)
    outcomes = {
        (threshold, gap): overlap or any(
            (gap and enough_overlap(labels >= 4, gap))
            or (threshold is not None and enough_overlap(probability >= threshold, gap))
            for labels, probability in windows
        )
        for threshold, gap in rules
    }
    return outcomes, turns >= MIN_SPEAKER_TURN_FRAMES


def summarize(windows, groups, rule):
    fixed = Counter(reference for reference, _ in windows)
    chosen = Counter()
    for group in groups:
        eligible = (probe for probe in group if not probe["turn"] and not probe["overlap"][rule])
        best = max(eligible, key=lambda probe: probe["score"], default=None)
        chosen[best["reference"] if best else "empty"] += 1
    return {
        "fixed_mixed": fixed["mixed"],
        "fixed_solo": fixed["solo"],
        "mixed_allowed": sum(reference == "mixed" and not outcomes[rule] for reference, outcomes in windows),
        "solo_rejected": sum(reference == "solo" and outcomes[rule] for reference, outcomes in windows),
        "mixed_selected": chosen["mixed"],
        "solo_selected": chosen["solo"],
        "other_selected": sum(count for kind, count in chosen.items() if kind not in ("empty", "mixed", "solo")),
        "groups_without_selection": chosen["empty"],
        "speaker_groups": len(groups),
    }


def evaluate(manifest_path, manifest, digest, probes_path, detector, rules):
    raw = probes_path.read_bytes()
    probes = json.loads(raw)
    cases = manifest["cases"]
    require(probes["version"] == 1 and probes["manifest_sha256"] == digest,
            "Observed probes belong to a different manifest.")
    require(bool(probes["cases"]) and probes["cases"].keys() <= {case["id"] for case in cases},
            "Observed probe collection is empty or contains unknown recording IDs.")

    device_windows = defaultdict(list)
    device_groups = defaultdict(list)
    for case in cases:
        pcm, duration = load_audio(manifest_path.parent, case)
        cache = {}
        device = case["device"]
        for start in range(0, duration, WINDOW_MS):
            end = min(duration, start + WINDOW_MS)
            if end - start < MIN_PROBE_MS:
                break
            reference, _ = reference_class(case["segments"], start, end)
            if reference in ("solo", "mixed"):
                outcomes, _ = assess(detector, pcm, start, end, cache, rules)
                device_windows[device].append((reference, outcomes))

        for probes_for_speaker in probes["cases"].get(case["id"], {}).values():
            group = []
            for probe in probes_for_speaker:
                start, end = probe["start_ms"], probe["end_ms"]
                require(interval(start, end, pcm.size * 1000 // SAMPLE_RATE)
                        and MIN_PROBE_MS <= end - start <= MAX_SAMPLE_SECONDS * 1000,
                        "Observed probe is outside the recording or the product duration range.")
                try:
                    voiced, quality = pcm_quality(pcm[start * SAMPLE_RATE // 1000:end * SAMPLE_RATE // 1000])
                except SampleRejected:
                    continue
                reference, _ = reference_class(case["segments"], start, end)
                overlap, turn = assess(detector, pcm, start, end, cache, rules)
                group.append({"reference": reference, "overlap": overlap, "turn": turn, "score": voiced * quality})
            device_groups[device].append(group)

    windows = [row for rows in device_windows.values() for row in rows]
    groups = [group for device in device_groups.values() for group in device]
    require(windows and groups, "Expected both fixed windows and actual candidate groups.")
    return {
        "dataset": manifest["dataset"],
        "dataset_revision": manifest["dataset_revision"],
        "manifest_sha256": digest,
        "observed_probe_sha256": hashlib.sha256(raw).hexdigest(),
        "recordings": len(cases),
        "sessions": len({row["session"] for row in cases}),
        "recordings_with_observed_candidates": len(probes["cases"]),
        "variants": {
            rule_key(rule): {
                **summarize(windows, groups, rule),
                "by_device": {
                    device: summarize(device_windows[device], device_groups[device], rule)
                    for device in sorted(device_windows.keys() | device_groups.keys())
                },
            }
            for rule in rules
        },
    }


def passes_development_gate(candidate, baseline):
    return (candidate["mixed_selected"] < baseline["mixed_selected"]
            and candidate["solo_selected"] >= baseline["solo_selected"]
            and candidate["solo_rejected"] <= baseline["solo_rejected"]
            and candidate["mixed_allowed"] <= baseline["mixed_allowed"])


def comparison(data, detector):
    manifests = {}
    for split, (manifest_name, probes_name) in SPLITS.items():
        manifest_path = data / manifest_name
        manifest, digest = read_manifest(manifest_path)
        manifests[split] = manifest_path, manifest, digest, data / probes_name
    for left, right in combinations(manifests.values(), 2):
        for field in ("session", "source_sha256"):
            require({row[field] for row in left[1]["cases"]}.isdisjoint(row[field] for row in right[1]["cases"]),
                    f"Development and evaluation splits share {field}.")

    development = evaluate(*manifests["dev"], detector, DEVELOPMENT_RULES)
    baseline = development["variants"]["argmax"]
    passing = [key for key, row in development["variants"].items() if passes_development_gate(row, baseline)]
    print(f"DEV variants passing the gate: {', '.join(passing) or 'none'}", flush=True)
    results = {"dev": development}
    for split in ("eval1", "eval2"):
        results[split] = evaluate(*manifests[split], detector, HOLDOUT_RULES)
        print(f"{split.upper()} evaluated", flush=True)
    return {
        "version": 1,
        "model_sha256": MODEL_SHA256,
        "baseline_quality_version": ARGMAX_QUALITY_VERSION,
        "fixed_window_ms": WINDOW_MS,
        "minimum_reference_overlap_ms": MIN_REFERENCE_OVERLAP_MS,
        "minimum_overlap_frames": MIN_OVERLAP_FRAMES,
        "frame_shift_samples": FRAME_SHIFT_SAMPLES,
        "sample_rate": SAMPLE_RATE,
        "split_sessions_and_wave_hashes_disjoint": True,
        "development_variants_passing_gate": passing,
        "frozen_holdout_rules": [rule_key(rule) for rule in HOLDOUT_RULES],
        "splits": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/verification"))
    parser.add_argument("--model", type=Path, default=Path("data/models/voice-overlap-pyannote-3.0/model.onnx"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = comparison(args.data, SpeakerOverlapDetector(args.model))
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
