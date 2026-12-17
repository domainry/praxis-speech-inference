"""Local SOTA Qwen3-ASR-1.7B inference engine paired with Nemotron-3 speaker tracks.

Uses Apple Silicon MPS (float16, batch_size=1 for zero padding NaNs) or CUDA/CPU,
and transcribes non-overlapping Nemotron-3 speaker turns directly so both ASR accuracy
and multi-speaker separation reach local SOTA.
"""

import os
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
MAX_TURN_MS = 25_000
TURN_PAD_MS = 120
SAME_SPEAKER_MERGE_GAP_MS = 400
MIN_TURN_MS = 250


def exclusive_speaker_turns(tracks: list[dict], duration_ms: int) -> list[dict]:
    """Convert potentially overlapping Nemotron-3 speaker tracks into clean sequential turns.

    - Drops short (<1.2s) sub-intervals completely contained inside another active turn
      so overlapping interjections don't duplicate the primary speaker's words.
    - Splits overlapping transitions at the incoming speaker's start_ms.
    - Merges consecutive turns from the same speaker separated by <= 400ms.
    - Splits any turn longer than 25s into bounded chunks for fast LLM decoding.
    """
    if not tracks:
        return []
    ordered = sorted(
        (
            {
                "start_ms": max(0, int(t["start_ms"])),
                "end_ms": min(duration_ms, int(t["end_ms"])),
                "speaker": str(t["speaker"]),
            }
            for t in tracks
            if int(t["end_ms"]) > int(t["start_ms"])
        ),
        key=lambda t: (t["start_ms"], -(t["end_ms"] - t["start_ms"])),
    )

    # Filter out short segments completely buried inside a longer preceding turn
    filtered: list[dict] = []
    for cur in ordered:
        if filtered:
            prev = filtered[-1]
            if cur["start_ms"] >= prev["start_ms"] and cur["end_ms"] <= prev["end_ms"]:
                if (cur["end_ms"] - cur["start_ms"]) < 1500:
                    continue
        filtered.append(cur)

    # Resolve overlaps sequentially
    sequential: list[dict] = []
    for cur in filtered:
        s, e, spk = cur["start_ms"], cur["end_ms"], cur["speaker"]
        if sequential:
            prev = sequential[-1]
            if s < prev["end_ms"]:
                if spk == prev["speaker"]:
                    prev["end_ms"] = max(prev["end_ms"], e)
                    continue
                # Split at incoming speaker onset if both sides keep meaningful speech
                if s - prev["start_ms"] >= MIN_TURN_MS and e - s >= MIN_TURN_MS:
                    prev["end_ms"] = s
                elif e > prev["end_ms"]:
                    s = prev["end_ms"]
                else:
                    continue
            elif spk == prev["speaker"] and s - prev["end_ms"] <= SAME_SPEAKER_MERGE_GAP_MS:
                prev["end_ms"] = max(prev["end_ms"], e)
                continue
        if e - s >= MIN_TURN_MS:
            sequential.append({"start_ms": s, "end_ms": e, "speaker": spk})

    # Normalize speaker IDs to 0, 1, 2... in order of first appearance & cap turn length
    speaker_map: dict[str, str] = {}
    output: list[dict] = []
    for turn in sequential:
        local_id = speaker_map.setdefault(turn["speaker"], str(len(speaker_map)))
        s, e = turn["start_ms"], turn["end_ms"]
        while e - s > MAX_TURN_MS:
            output.append({"start_ms": s, "end_ms": s + MAX_TURN_MS, "speaker_local_id": local_id})
            s += MAX_TURN_MS
        if e - s >= MIN_TURN_MS:
            output.append({"start_ms": s, "end_ms": e, "speaker_local_id": local_id})
    return output


def vad_frames_to_turns(speaking_ms, duration_ms: int) -> list[dict]:
    """Fallback turn builder from Silero VAD voiced frame timestamps when no diarizer is present."""
    if speaking_ms is None or len(speaking_ms) == 0:
        return []
    pts = [int(x) for x in speaking_ms]
    turns: list[dict] = []
    cur_s, cur_e = pts[0], pts[0] + 32
    for p in pts[1:]:
        if p - cur_e <= 600 and (p + 32 - cur_s) <= MAX_TURN_MS:
            cur_e = p + 32
        else:
            if cur_e - cur_s >= MIN_TURN_MS:
                turns.append({"start_ms": max(0, cur_s), "end_ms": min(duration_ms, cur_e), "speaker_local_id": "0"})
            cur_s, cur_e = p, p + 32
    if cur_e - cur_s >= MIN_TURN_MS:
        turns.append({"start_ms": max(0, cur_s), "end_ms": min(duration_ms, cur_e), "speaker_local_id": "0"})
    return turns


class Qwen3ASREngine:
    """Wrapper around Qwen3ASRModel (fp16 on Apple MPS, bf16 on CUDA, fp32 on CPU)."""

    def __init__(self, model_dir: Path):
        import torch
        from qwen_asr import Qwen3ASRModel

        if torch.backends.mps.is_available():
            device, dtype = "mps", torch.float16
        elif torch.cuda.is_available():
            device, dtype = "cuda:0", torch.bfloat16
        else:
            device, dtype = "cpu", torch.float32

        self.device = device
        self.model = Qwen3ASRModel.from_pretrained(
            str(model_dir),
            dtype=dtype,
            device_map=device,
            max_inference_batch_size=1,
            max_new_tokens=192,
        )

    def transcribe_wav(self, wav_path, duration_ms: int, *, tracks=None, speech_confirmation=None, language=None) -> list[dict]:
        with wave.open(str(wav_path), "rb") as sound:
            pcm = np.frombuffer(sound.readframes(sound.getnframes()), dtype="<i2").astype(np.float32) / 32768.0

        turns = exclusive_speaker_turns(tracks, duration_ms) if tracks else []
        if not turns and speech_confirmation is not None:
            activity = speech_confirmation.activity(wav_path)
            turns = vad_frames_to_turns(activity.speaking_ms, duration_ms)
        if not turns and duration_ms >= MIN_TURN_MS:
            turns = [{"start_ms": 0, "end_ms": min(duration_ms, MAX_TURN_MS), "speaker_local_id": "0"}]

        lang_hint = None
        if language and language.lower() not in ("auto", ""):
            lang_map = {"zh": "Chinese", "en": "English", "ja": "Japanese", "yue": "Cantonese", "ko": "Korean"}
            lang_hint = lang_map.get(language.lower())

        segments: list[dict] = []
        for turn in turns:
            s_pad = max(0, turn["start_ms"] - TURN_PAD_MS)
            e_pad = min(duration_ms, turn["end_ms"] + TURN_PAD_MS)
            clip = pcm[s_pad * (SAMPLE_RATE // 1000) : e_pad * (SAMPLE_RATE // 1000)]
            if clip.size < MIN_TURN_MS * (SAMPLE_RATE // 1000):
                continue
            res = self.model.transcribe(audio=(clip, SAMPLE_RATE), language=lang_hint)[0]
            text = (res.text or "").strip()
            if not text or text in ("!", "。", "，", ".", ","):
                continue
            row = {
                "start_ms": turn["start_ms"],
                "end_ms": turn["end_ms"],
                "speaker_local_id": turn["speaker_local_id"],
                "text": text,
            }
            if res.language:
                row["language"] = res.language.lower()
            segments.append(row)
        return segments
