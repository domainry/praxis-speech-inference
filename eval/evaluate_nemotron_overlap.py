"""Compare streaming and full-attention NeMo speaker probabilities on fixed voice probes."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from evaluate_recordings import interval, require
from evaluate_voice_overlap import MIN_PROBE_MS, load_audio, read_manifest, reference_class
from native_voice_worker import (DiarizationModel, MAX_SAMPLES, MIN_COMBINED_OVERLAP, RATE,
                                 peak_second_speaker, voice_probe_scores)
from speaker_overlap import voice_context
from voiceprint import NATIVE_SECONDARY_SPEAKER_PROBABILITY


def evaluate(manifest_path, probe_path, library, weights):
    manifest, manifest_sha256 = read_manifest(manifest_path)
    raw = probe_path.read_bytes()
    plan = json.loads(raw)
    require(isinstance(plan, dict) and plan.get("version") == 1 and plan.get("manifest_sha256") == manifest_sha256
            and isinstance(plan.get("probes"), list) and plan["probes"], "候选清单与录音清单不匹配。")
    cases = {case["id"]: case for case in manifest["cases"]}
    intervals = defaultdict(set)
    for probe in plan["probes"]:
        require(isinstance(probe, dict) and probe.keys() == {"case", "start_ms", "end_ms"}, "候选区间字段无效。")
        key, start_ms, end_ms = probe["case"], probe["start_ms"], probe["end_ms"]
        require(isinstance(key, str) and type(start_ms) is int and type(end_ms) is int, "候选区间数据类型无效。")
        bounds = (start_ms, end_ms)
        require(key in cases and bounds not in intervals[key], "候选清单中存在未知录音或重复区间。")
        intervals[key].add(bounds)
    library_sha256, weights_sha256 = digest(library), digest(weights)
    model = DiarizationModel(str(library), str(weights))
    try:
        rows = []
        for key, regions in sorted(intervals.items()):
            case = cases[key]
            pcm, duration = load_audio(manifest_path.parent, case)
            for start_ms, end_ms in sorted(regions):
                require(interval(start_ms, end_ms, duration) and MIN_PROBE_MS <= end_ms - start_ms <= MAX_SAMPLES * 1000 // RATE,
                        "候选区间超出允许的时间或长度。")
                start, end = start_ms * RATE // 1000, end_ms * RATE // 1000
                left, right = voice_context(len(pcm), start, end)
                reference, overlap = reference_class(case["segments"], start_ms, end_ms)
                context = pcm[left:right]
                streaming = model.probabilities(context, full_attention=False)
                full = model.probabilities(context, full_attention=True)
                isolated = None
                if start != left or end != right:
                    isolated = model.probabilities(pcm[start:end], full_attention=True)
                baseline, corroborated, turn = voice_probe_scores(
                    full, start - left, end - left, model.frame_ms, isolated)
                scores = {"streaming": peak_second_speaker(streaming, left, start, end, model.frame_ms),
                          "full_attention": baseline}
                rows.append({"case": key, "start_ms": start_ms, "end_ms": end_ms, "reference": reference,
                             "longest_reference_overlap_ms": overlap, "audio_sha256": case["source_sha256"],
                             "peak_secondary_speaker_probability_200ms": scores,
                             "crop_checked": isolated is not None,
                             "corroborated_crop_overlap": corroborated, "crop_turn": turn,
                             "additional_veto": baseline < NATIVE_SECONDARY_SPEAKER_PROBABILITY <= max(corroborated, turn)})
        return {"scope": "diagnostic", "manifest_sha256": manifest_sha256, "probe_sha256": hashlib.sha256(raw).hexdigest(),
                "native_library_sha256": library_sha256, "weights_sha256": weights_sha256, "frame_ms": model.frame_ms,
                "min_combined_overlap": MIN_COMBINED_OVERLAP, "speaker_threshold": NATIVE_SECONDARY_SPEAKER_PROBABILITY,
                "probes": rows}
    finally:
        model.close()


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("probes", type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = evaluate(args.manifest, args.probes, args.library.resolve(), args.weights.resolve())
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"复测失败：{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
