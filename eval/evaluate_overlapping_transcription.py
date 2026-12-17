"""Evaluate whether separated audio can recover speech missing from a transcript."""

import argparse
import hashlib
import http.client
import io
import json
import math
import wave
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from time import monotonic

import numpy as np

from evaluate_recordings import diarization, normalize_text, ratio, require, speaker_text_errors
from evaluate_voice_overlap import MIN_REFERENCE_OVERLAP_MS, longest_overlap
from native_diarization import NativeSpeakerDiarizer
from server import inference_token_from_environment
from speaker_tracks import _active_spans, maximum_overlap_mapping


ANCHOR_SIMILARITY = 0.65
DUPLICATE_SIMILARITY = 0.55
MIN_RECOVERED_CHARACTERS = 2
VARIANTS = ("baseline", "full_separation", "overlap_routed_separation", "supplemented")
RETRY_VARIANTS = ("local_overlap_retry", "local_overlap_retry_gain")
OVERLAP_METRICS = ("overlap_reference_ms", "overlap_predicted_ms", "overlap_detected_ms")
RETRY_CONTEXT_MS = 500
SAMPLES_PER_MS = 16
RETRY_TARGET_DBFS = -26
RETRY_MAX_GAIN_DB = 12


def duration(row):
    return row["end_ms"] - row["start_ms"]


def shared_time(first, second):
    return max(0, min(first["end_ms"], second["end_ms"]) - max(first["start_ms"], second["start_ms"]))


def similarity(first, second):
    return SequenceMatcher(None, first, second, autojunk=False).ratio() if first and second else 0


def primary_anchors(baseline, streams):
    anchors = {}
    votes = Counter()
    for channel, stream in enumerate(streams):
        for index, row in enumerate(stream):
            text = normalize_text([row])
            matches = []
            for ref in baseline:
                shared = shared_time(row, ref)
                if not ref["speaker"] or shared * 2 < min(duration(ref), duration(row)):
                    continue
                agreement = similarity(text, normalize_text([ref]))
                if agreement >= ANCHOR_SIMILARITY:
                    matches.append((agreement, shared, ref))
            if matches:
                _, shared, ref = max(matches, key=lambda match: match[:2])
                anchors[channel, index] = ref["speaker"]
                votes[channel, ref["speaker"]] += shared
    labels, _ = maximum_overlap_mapping(votes)
    return anchors, labels


def supplement(baseline, streams, overlaps, *, retry=None):
    anchors, labels = primary_anchors(baseline, streams)
    used_labels = {row["speaker"] for row in baseline}
    secondary_labels = []
    for channel in range(len(streams)):
        label = f"overlap-{channel + 1}"
        while label in used_labels:
            label += "-secondary"
        secondary_labels.append(label)
    additions = []
    for channel, stream in enumerate(streams if retry is None else retry):
        other_channel = 1 - channel
        label = labels.get(channel, secondary_labels[channel])
        for index, row in enumerate(stream):
            text = normalize_text([row])
            if len(text) < MIN_RECOVERED_CHARACTERS or (retry is None and (channel, index) in anchors):
                continue
            spans = [(max(start, row["start_ms"]), min(end, row["end_ms"]))
                     for start, end in overlaps if start < row["end_ms"] and row["start_ms"] < end]
            if longest_overlap(spans) < MIN_REFERENCE_OVERLAP_MS or sum(end - start for start, end in spans) * 2 < duration(row):
                continue
            def duplicate(other):
                candidate = normalize_text([other])
                return (retry is not None and text in candidate) or similarity(text, candidate) >= DUPLICATE_SIMILARITY

            if any(shared_time(row, ref) and duplicate(ref) for ref in baseline):
                continue
            corroborated = [(partner, anchors[other_channel, partner_index])
                            for partner_index, partner in enumerate(streams[other_channel])
                            if (other_channel, partner_index) in anchors and shared_time(row, partner) * 2 >= duration(row)]
            if not corroborated or any(primary == label or duplicate(partner)
                                       for partner, primary in corroborated):
                continue
            additions.append(dict(row, speaker=label))
    return additions


def scores(reference, hypothesis):
    activity, _, _ = diarization(reference, hypothesis)
    characters, edits = speaker_text_errors(reference, hypothesis)
    return {"reference_chars": characters, "attributed_edits": edits, "segments": len(hypothesis),
            **{field: activity[field] for field in OVERLAP_METRICS}}


def summarize(results):
    result = {"recordings": len(results), "sessions": len({row["session"] for row in results}),
              "routed_to_full_separation": sum(row["routed_to_full_separation"] for row in results),
              "supplemented_recordings": sum(bool(row["additional_segments"]) for row in results),
              "additional_segments": sum(len(row["additional_segments"]) for row in results)}
    activity = {key: sum(row["activity_scores"][key] for row in results) for key in OVERLAP_METRICS}
    result["activity_only"] = dict(activity, overlap_recall=ratio(activity["overlap_detected_ms"], activity["overlap_reference_ms"]),
                                   overlap_precision=ratio(activity["overlap_detected_ms"], activity["overlap_predicted_ms"]))
    variants = VARIANTS + (RETRY_VARIANTS if "retry" in results[0] else ())
    for variant in variants:
        metrics = Counter()
        for row in results:
            metrics.update(row["scores"][variant])
        result[variant] = dict(metrics, cpcer=ratio(metrics["attributed_edits"], metrics["reference_chars"]),
                               overlap_recall=ratio(metrics["overlap_detected_ms"], metrics["overlap_reference_ms"]),
                               false_overlap_ms=metrics["overlap_predicted_ms"] - metrics["overlap_detected_ms"])
        if variant in RETRY_VARIANTS:
            result[variant]["added_segments"] = sum(len(row["retry"][variant]["additional_segments"]) for row in results)
    return result


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def retry_windows(overlaps, duration_ms):
    continuous = []
    for start, end in overlaps:
        if continuous and start == continuous[-1][1]:
            continuous[-1] = (continuous[-1][0], end)
        else:
            continuous.append((start, end))
    windows = []
    for start, end in continuous:
        if end - start < MIN_REFERENCE_OVERLAP_MS:
            continue
        left, right = max(0, start - RETRY_CONTEXT_MS), min(duration_ms, end + RETRY_CONTEXT_MS)
        if windows and left <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(right, windows[-1][1]))
        else:
            windows.append((left, right))
    return windows


def render_retry_audio(pcm, start, end, boost):
    samples = pcm[start * SAMPLES_PER_MS:end * SAMPLES_PER_MS]
    gain = 1.0
    if boost:
        signal = samples.astype(np.float64) / 32768
        peak = float(np.max(np.abs(signal)))
        rms = float(np.sqrt(np.mean(signal ** 2)))
        if rms:
            gain = max(1.0, min(10 ** (RETRY_MAX_GAIN_DB / 20), 10 ** (RETRY_TARGET_DBFS / 20) / rms, 0.98 / peak))
            samples = np.rint(samples * gain).astype("<i2")
    data = io.BytesIO()
    with wave.open(data, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(samples.tobytes())
    return data.getvalue(), gain


def local_transcription(wav, expected_components):
    auth = inference_token_from_environment()
    headers = {"Content-Type": "audio/wav"}
    if auth:
        headers["Authorization"] = f"Bearer {auth}"
    connection = http.client.HTTPConnection("127.0.0.1", 8000, timeout=90)
    try:
        connection.request("POST", "/v1/transcribe", body=wav, headers=headers)
        with connection.getresponse() as response:
            result = json.load(response)
            if response.status == 422 and result.get("code") == "no_speech":
                result = result.get("receipt", {})
            elif response.status != 200:
                raise RuntimeError(f"本地转录接口返回 HTTP {response.status}。")
    finally:
        connection.close()
    require(result.get("parameters", {}).get("components") == expected_components,
            "本地转录模型与固定分离对照不同。")
    return result["segments"]


def retry_overlaps(stems, stems_dir, windows, frame_count, expected_components, decode=local_transcription):
    results = {variant: [[], []] for variant in RETRY_VARIANTS}
    observations = []
    for channel, stem in enumerate(stems):
        name = stem["wav"]
        require(Path(name).name == name, "两路分离文件名无效。")
        path = stems_dir / name
        require(file_hash(path) == stem["sha256"], f"分离音频 {name} 的校验和不符。")
        with wave.open(str(path), "rb") as stream:
            require(stream.getparams()[:4] == (1, 2, 16000, frame_count), f"分离音频 {name} 的时长或格式不符。")
            pcm = np.frombuffer(stream.readframes(frame_count), dtype="<i2")
        require(len(pcm) == frame_count, f"分离音频 {name} 内容不完整。")
        for start, end in windows:
            fresh = None
            for variant in RETRY_VARIANTS:
                audio, gain = render_retry_audio(pcm, start, end, variant == "local_overlap_retry_gain")
                started = monotonic()
                reused = gain == 1.0 and fresh is not None
                heard = fresh if reused else decode(audio, expected_components)
                if variant == "local_overlap_retry":
                    fresh = heard
                for row in heard:
                    left, right = start + row["start_ms"], start + row["end_ms"]
                    require(start <= left < right <= end, "重解码的转录时间超出了输入区间。")
                    results[variant][channel].append({**row, "start_ms": left, "end_ms": right})
                observations.append({"channel": channel + 1, "start_ms": start, "end_ms": end, "variant": variant,
                                     "gain_db": round(20 * math.log10(gain), 2), "segments": len(heard),
                                     "reused": reused, "elapsed_ms": round((monotonic() - started) * 1000)})
    return results, observations


def replay(input_report, audio_dir, model, retry_stems=None):
    raw = input_report.read_bytes()
    source = json.loads(raw)
    if retry_stems is not None:
        expected_components = dict(source["asr"]["components"])
        if confirmation := source["asr"].get("speech_confirmation"):
            vad_name, vad_version = expected_components["vad_model"]
            expected_components["vad_model"] = [vad_name, f"{vad_version}+{confirmation}"]
    results = {}
    by_group, by_session = defaultdict(list), defaultdict(list)
    for case in source["cases"]:
        name = case["id"]
        require(name not in results and Path(case["wav"]).name == case["wav"], "输入包含重复样本或无效文件名。")
        wav = audio_dir / case["wav"]
        require(file_hash(wav) == case["wav_sha256"], f"样本 {name} 的原始音频指纹不符。")
        with wave.open(str(wav), "rb") as source_audio:
            if retry_stems is not None:
                require(source_audio.getparams()[:3] == (1, 2, 16000), f"样本 {name} 不是标准 PCM WAV。")
            frame_count = source_audio.getnframes()
            duration_ms = round(frame_count * 1000 / source_audio.getframerate())
        start = monotonic()
        tracks = model.activity(wav, duration_ms)
        track_ms = round((monotonic() - start) * 1000)
        simultaneous = [(start, end) for start, end, speakers in _active_spans(tracks) if len(speakers) == 2]
        routed = longest_overlap(simultaneous) >= MIN_REFERENCE_OVERLAP_MS
        baseline = case["hypotheses"]["baseline"]["segments"]
        streams = [stream["segments"] for stream in case["hypotheses"]["separated"]]
        require(len(streams) == 2, f"样本 {name} 缺少两路分离转录。")
        separated = [*streams[0], *streams[1]]
        extra = supplement(baseline, streams, simultaneous) if routed else []
        reference = case["segments"]
        activity_scores, _, _ = diarization(reference, tracks)
        hypotheses = {"baseline": baseline, "full_separation": separated,
                      "overlap_routed_separation": separated if routed else baseline, "supplemented": [*baseline, *extra]}
        retry = {}
        if retry_stems is not None:
            windows = retry_windows(simultaneous, duration_ms)
            candidates, observations = retry_overlaps(case["hypotheses"]["separated"], retry_stems, windows, frame_count, expected_components)
            for variant, candidate in candidates.items():
                additions = supplement(baseline, streams, simultaneous, retry=candidate)
                retry[variant] = {
                    "additional_segments": [{key: segment[key] for key in ("start_ms", "end_ms", "speaker")} for segment in additions],
                    "decodes": [item for item in observations if item["variant"] == variant],
                }
                hypotheses[variant] = [*baseline, *additions]
        row = {"wav_sha256": case["wav_sha256"], "session": case["session"], "group": case["group"],
               "device": case.get("device"), "track_ms": track_ms, "separation_ms": case["separation_ms"],
               "separated_transcription_ms": sum(stream["ms"] for stream in case["hypotheses"]["separated"]),
               "routed_to_full_separation": routed, "two_speaker_activity_ms": sum(end - start for start, end in simultaneous),
               "activity_scores": {key: activity_scores[key] for key in OVERLAP_METRICS},
               "additional_segments": [{key: segment[key] for key in ("start_ms", "end_ms", "speaker")} for segment in extra],
               "scores": {key: scores(reference, value) for key, value in hypotheses.items()}}
        if retry:
            row["retry"] = retry
        results[name] = row
        by_group[case["group"]].append(row)
        by_session[case["session"]].append(row)
    require(results, "缺少可核对的公开样本。")
    result = {"version": 2 if retry_stems is not None else 1,
            "input_report_sha256": hashlib.sha256(raw).hexdigest(), "selection": source["selection"],
            "track_configuration": model.configuration, "min_overlap_ms": MIN_REFERENCE_OVERLAP_MS,
            "anchor_similarity": ANCHOR_SIMILARITY, "duplicate_similarity": DUPLICATE_SIMILARITY,
            "min_recovered_characters": MIN_RECOVERED_CHARACTERS,
            "total": summarize(list(results.values())), "by_group": {key: summarize(rows) for key, rows in by_group.items()},
            "by_session": {key: summarize(rows) for key, rows in by_session.items()}, "cases": results}
    if retry_stems is not None:
        result["retry_configuration"] = {"context_ms_per_side": RETRY_CONTEXT_MS, "target_rms_dbfs": RETRY_TARGET_DBFS,
                                         "max_gain_db": RETRY_MAX_GAIN_DB,
                                         "fixed_separator": source["separator"], "fixed_asr": source["asr"]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("separation_report", type=Path, help="含原始和两路分离转录、参考时间轴的离线对照报告")
    parser.add_argument("audio_dir", type=Path)
    parser.add_argument("nemo_binary", type=Path)
    parser.add_argument("nemo_model", type=Path)
    parser.add_argument("--retry-overlap-asr", type=Path, metavar="STEMS_DIR",
                        help="核对已保存的分离音频，并在本机 8000 转录接口重解码独立轨道检测到的重叠区间")
    args = parser.parse_args()
    model = None
    try:
        model = NativeSpeakerDiarizer(args.nemo_binary, args.nemo_model)
        results = replay(args.separation_report, args.audio_dir, model, args.retry_overlap_asr)
    except (KeyError, OSError, ValueError, RuntimeError, wave.Error) as error:
        parser.exit(2, f"交叉发言复测失败：{error}\n")
    finally:
        if model is not None:
            model.close()
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
