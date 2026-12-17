"""Score a continuous Recorder capture against its public source WAV."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import wave

import numpy as np

from evaluate_recordings import (
    PCM_RATE, diarization, edit_distance, load_annotated_corpus, normalize_text,
    read_analysis_windows, read_recording, read_recording_info, record_id, regular_audio_file, require, speaker_text_errors,
)
from recorder_evidence import LOCAL_DSN_FILE, audio_root, read_snapshot


def audio_envelope(audio, start, end):
    audio.setpos(start * PCM_RATE)
    pcm = np.frombuffer(audio.readframes((end - start) * PCM_RATE), dtype="<i2").astype(float)
    return np.sqrt(np.mean(pcm.reshape(-1, PCM_RATE // 100) ** 2, axis=1))


def capture_alignment(reference, captured):
    for audio in (reference, captured):
        require((audio.getframerate(), audio.getnchannels(), audio.getsampwidth(), audio.getcomptype())
                == (PCM_RATE, 1, 2, "NONE"), "参考和采集音频必须为 16 kHz 单声道 PCM S16LE WAV。")
        require(audio.getnframes() > 0, "参考和采集 WAV 都需要包含音频样本。")
    capture_frames = captured.getnframes()
    if capture_frames <= reference.getnframes() and all(
            reference.readframes(count) == captured.readframes(count)
            for count in (min(PCM_RATE, capture_frames - start) for start in range(0, capture_frames, PCM_RATE))):
        return {"method": "exact_pcm_prefix", "captured_minus_source_ms": 0}

    seconds = min(reference.getnframes(), capture_frames) // PCM_RATE
    require(seconds >= 30, "可对齐的录音长度不足 30 秒。")
    anchors = []
    for second in np.linspace(3, seconds - 13, 7, dtype=int):
        reference_rms = audio_envelope(reference, second, second + 8)
        captured_rms = audio_envelope(captured, second - 2, second + 10)
        expected = reference_rms - reference_rms.mean()
        candidates = np.lib.stride_tricks.sliding_window_view(captured_rms, expected.size)
        centered = candidates - candidates.mean(axis=1, keepdims=True)
        norms = np.maximum(np.linalg.norm(centered, axis=1) * np.linalg.norm(expected), 1e-9)
        correlation = np.einsum("ij,j->i", centered, expected) / norms
        peak = int(np.argmax(correlation))
        anchors.append({"source_ms": int(second) * 1000, "captured_minus_source_ms": (peak - 200) * 10,
                        "correlation": float(correlation[peak])})
    good = [anchor for anchor in anchors if anchor["correlation"] >= 0.5]
    require(len(good) >= 4, "采集音频缺少足够的原音对齐证据。")
    offset = int(median(anchor["captured_minus_source_ms"] for anchor in good))
    confirmed = [anchor for anchor in good if abs(anchor["captured_minus_source_ms"] - offset) <= 100]
    require(len(confirmed) >= 4 and confirmed[-1]["source_ms"] - confirmed[0]["source_ms"] >= (seconds - 16) * 500,
            "不同时间位置的音频对齐结果不一致。")
    return {"method": "energy_envelope", "captured_minus_source_ms": offset, "anchors": anchors}


def score_shared_interval(reference, hypothesis, start, end):
    utterances = [*reference, *hypothesis]
    # Contract the bounds to exclude partial text at the start or end.
    for entry in sorted(utterances, key=lambda row: row["start_ms"]):
        if entry["start_ms"] < start < entry["end_ms"]:
            start = entry["end_ms"]
    for entry in sorted(utterances, key=lambda row: row["end_ms"], reverse=True):
        if entry["start_ms"] < end < entry["end_ms"]:
            end = entry["start_ms"]
    require(start < end, "参考文本与转录之间没有可完整评分的公共区间。")
    truth = [row for row in reference if start <= row["start_ms"] and row["end_ms"] <= end]
    output = [row for row in hypothesis if start <= row["start_ms"] and row["end_ms"] <= end]
    expected_text = normalize_text(truth)
    require(expected_text, "公共区间没有人工参考正文。")
    characters = edit_distance(expected_text, normalize_text(output))
    paired_chars, paired_errors = speaker_text_errors(truth, output)
    time, _, _ = diarization(truth, output)
    duration_error_ms = sum(time[key] for key in ("missed_ms", "false_alarm_ms", "confusion_ms"))
    return {
        "scored_source_ms": [start, end], "reference_characters": len(expected_text), "character_errors": characters,
        "character_error_rate": characters / len(expected_text), "speaker_attributed_reference_characters": paired_chars,
        "speaker_attributed_character_errors": paired_errors, "speaker_attributed_character_error_rate": paired_errors / paired_chars,
        "diarization": time, "diarization_error_rate": duration_error_ms / time["reference_speaker_ms"],
        "reference_speakers": len({row["speaker"] for row in truth}), "model_utterances": len(output),
    }


def evaluate(source_path, manifest, recording_id, tenant, owner, samples):
    require(record_id(recording_id) and tenant and owner and samples > 0, "缺少本次采集的录音、账号或样本数。")
    cases, manifest_digest, corpus, _ = load_annotated_corpus(manifest, diagnostic=True)
    with regular_audio_file(source_path) as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        reference = next((case for case in cases.values() if case["source_sha256"] == digest), None)
        require(reference is not None, "参考 WAV 指纹与人工标注清单不符。")
        with read_snapshot(LOCAL_DSN_FILE) as db:
            info = read_recording_info(db, recording_id)
            require(info and (info["tenant_id"], info["owner_user_id"], info["source"], info["status"])
                    == (tenant, owner, "microphone", "succeeded"), "本次账号的采集录音尚未完成转录。")
            recorded = dict(reference, source_sha256=info["source_sha256"], duration_ms=info["duration_ms"])
            scope, status, segments, _ = read_recording(db, {"id": recording_id}, recorded,
                measure_voice_timing=False, audio_root=audio_root(), require_upload_receipt=True)
            evidence = status["audio_evidence"]
            require(evidence["wav_frames"] == samples and evidence["capture_timeline"]["gap_count"] == 0,
                    "评分需要样本数一致且连续的采集回执。")
            owner_digest = hashlib.sha256("\0".join(("recorder-owner-v1", tenant, owner)).encode()).hexdigest()
            saved_wave = audio_root() / owner_digest / info["storage_key"] / "normalized.wav"
            source.seek(0)
            with wave.open(source, "rb") as original, regular_audio_file(saved_wave) as stored, wave.open(stored, "rb") as capture:
                require(abs(original.getnframes() * 1000 - reference["duration_ms"] * PCM_RATE) < PCM_RATE,
                        "人工标注清单时长与参考 WAV 不一致。")
                alignment = capture_alignment(original, capture)
            offset = alignment["captured_minus_source_ms"]
            hypothesis = [dict(row, start_ms=row["start_ms"] - offset, end_ms=row["end_ms"] - offset) for row in segments]
            metrics = score_shared_interval(reference["segments"], hypothesis, max(0, -offset),
                min(reference["duration_ms"], samples * 1000 // PCM_RATE - offset))
            windows = read_analysis_windows(db, scope, info["duration_ms"])
            require(windows, "录音分析完成回执缺少推理窗口区间。")
            return {"scope": "public continuous capture diagnostic", "corpus": corpus, "reference_case": reference["id"],
                    "reference_wav_sha256": digest, "reference_manifest_sha256": manifest_digest,
                    "alignment": alignment, "captured_wav_sha256": status["normalized_wav_sha256"],
                    "capture_evidence": evidence, "model": status["model"], "time": status["time"], "metrics": metrics,
                    "analysis_windows": windows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("recording")
    parser.add_argument("tenant")
    parser.add_argument("owner")
    parser.add_argument("samples", type=int)
    args = parser.parse_args()
    try:
        report = evaluate(args.source, args.manifest, args.recording, args.tenant, args.owner, args.samples)
    except (ValueError, OSError, wave.Error, EOFError) as error:
        parser.exit(1, f"公开录音评分失败。{error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
