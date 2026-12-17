"""Compare standalone speaker tracks with Recorder's saved public-corpus transcription."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from compare_voice_overlap import clip_activity, predicts_overlap, read_prediction
from evaluate_recordings import (diarization, load_inputs, ratio, read_recording, require,
                                 require_distinct_recording_audio, speaker_text_errors)
from evaluate_voice_overlap import MIN_REFERENCE_OVERLAP_MS
from recorder_evidence import LOCAL_DSN_FILE, read_snapshot
from speaker_tracks import with_activity_labels


def score_attributed(reference, hypothesis):
    counts, _, _ = diarization(reference, hypothesis)
    chars, edits = speaker_text_errors(reference, hypothesis)
    return dict(counts, reference_chars=chars, attributed_edits=edits)


def segment_overlap(reference, hypothesis, activity):
    counts = Counter(total_segments=len(hypothesis), reference_overlap_segments=0, flagged_segments=0, flagged_correctly=0)
    for row in hypothesis:
        start, end = row["start_ms"], row["end_ms"]
        expected = predicts_overlap(reference, start, end)
        flagged = predicts_overlap(activity, start, end)
        counts["reference_overlap_segments"] += expected
        counts["flagged_segments"] += flagged
        counts["flagged_correctly"] += expected and flagged
    return dict(counts)


def compare_attribution(reference, hypothesis, tracks):
    return {
        "funasr": score_attributed(reference, hypothesis),
        "activity_only": diarization(reference, tracks)[0],
        "reassign_with_activity": score_attributed(reference, with_activity_labels(hypothesis, tracks)),
        "reassign_with_single_track": score_attributed(
            reference, with_activity_labels(hypothesis, tracks, require_single_track=True),
        ),
        "reassign_with_recording_rules": score_attributed(
            reference, with_activity_labels(hypothesis, tracks, require_single_track=True, recover_fragments=True),
        ),
        "reassign_with_reference": score_attributed(reference, with_activity_labels(hypothesis, reference)),
        "segment_overlap": segment_overlap(reference, hypothesis, tracks),
    }


def summarize(rows):
    metrics = defaultdict(Counter)
    for row in rows:
        for name, counts in row.items():
            metrics[name].update(counts)
    result = {
        name: dict(counts,
                   der=ratio(counts["missed_ms"] + counts["false_alarm_ms"] + counts["confusion_ms"], counts["reference_speaker_ms"]),
                   coverage_error_rate=ratio(counts["missed_ms"] + counts["false_alarm_ms"], counts["reference_speaker_ms"]),
                   overlap_recall=ratio(counts["overlap_detected_ms"], counts["overlap_reference_ms"]),
                   overlap_precision=ratio(counts["overlap_detected_ms"], counts["overlap_predicted_ms"]))
        for name, counts in metrics.items() if name != "segment_overlap"
    }
    for counts in result.values():
        if "reference_chars" in counts:
            counts["cpcer"] = ratio(counts["attributed_edits"], counts["reference_chars"])
    flags = metrics["segment_overlap"]
    result["segment_overlap"] = dict(flags, recall=ratio(flags["flagged_correctly"], flags["reference_overlap_segments"]),
                                      precision=ratio(flags["flagged_correctly"], flags["flagged_segments"]))
    return result


def score(dsn_file, corpus, run_path, audio_dir, predictions, model):
    cases, run, digest, source, _ = load_inputs(corpus, run_path, diagnostic=True)
    require({path.stem for path in predictions.glob("*.json")} == cases.keys(), "活动轨道必须覆盖固定清单中的全部样本。")
    results, groups, devices = {}, defaultdict(list), defaultdict(list)
    audio_digests = {}
    model_hash = file_hash(model)
    with read_snapshot(dsn_file) as db:
        owner = None
        for case_id, case in cases.items():
            audio = audio_dir / f"{case_id}.wav"
            require(file_hash(audio) == case["source_sha256"], f"样本 {case_id} 的轨道输入音频与清单不一致。")
            prediction = predictions / f"{case_id}.json"
            native_segments = read_prediction(prediction)
            tracks = clip_activity(native_segments, 0, case["duration_ms"])
            scope, metadata, hypothesis, _ = read_recording(db, run["recordings"][case_id], case, measure_voice_timing=False)
            require(metadata["status"] == "succeeded", f"样本 {case_id} 的转录未成功。")
            require(owner is None or owner == scope[1:], "同一次验收应使用同一 Recorder 租户和账号。")
            owner = scope[1:]
            require_distinct_recording_audio(audio_digests, case_id, metadata["normalized_wav_sha256"])
            reference = case["segments"]
            row = compare_attribution(reference, hypothesis, tracks)
            results[case_id] = row
            for label in case["scenarios"]:
                groups[label].append(row)
            devices[case["device"]].append(row)
    return {
        "version": 3, "corpus_sha256": digest, "source": source, "model_sha256": model_hash,
        "reassignment_rules": {
            "reassign_with_activity": "strict_majority_exclusive_activity_then_global_label_mapping",
            "reassign_with_single_track": "single_exclusive_track_with_strict_majority_then_global_label_mapping",
            "reassign_with_recording_rules": "whole_recording_attribution_with_fragment_and_majority_recovery",
        },
        "minimum_segment_overlap_ms": MIN_REFERENCE_OVERLAP_MS,
        "recordings": len(results), "total": summarize(results.values()),
        "by_scenario": {group: summarize(rows) for group, rows in sorted(groups.items())},
        "by_device": {device: summarize(rows) for device, rows in sorted(devices.items())},
        "cases": results,
    }


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    try:
        result = score(LOCAL_DSN_FILE, args.corpus, args.run, args.audio, args.predictions, args.model)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"验收失败：{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
