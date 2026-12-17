import hashlib
import math
import tempfile
import wave
from contextlib import ExitStack

import numpy as np

from models import configured_speaker_identity
from native_voice_worker import MIN_VOICED_MS, NATIVE_SECONDARY_SPEAKER_PROBABILITY
from speaker_overlap import (MIN_SPEAKER_TURN_FRAMES, OVERLAP_QUALITY_VERSION, WINDOW_SAMPLES,
                             shared_pause_before, speech_ranges)
from speaker_tracks import exclusive_intervals, voice_activity_conflicts


MIN_SAMPLE_MS = 2200  # Also enforced by the Go candidate selector.
SAMPLE_RATE = 16000
MAX_SAMPLE_SECONDS = 12
FRAME_SAMPLES = 320
ACTIVE_FRAME_RMS_FLOOR = 180
MIN_ACTIVE_FRACTION = 0.50
MAX_CLIPPED_FRACTION = 0.005
QUIET_CONFIRMATION_GAIN_LIMITS = (2.0, 4.0, 8.0)
NATIVE_VOICE_CONFLICT_MS = 200
CAM_DIMENSIONS = 192
QUALITY_VERSION = "pcm-activity-v1"
GUARDED_QUALITY_VERSION = f"{QUALITY_VERSION}+{OVERLAP_QUALITY_VERSION}+speaker-turn-v1+speech-minimum-v1"
QUIET_NATIVE_VERSION_PREFIX = "quiet-native-double-v6-"


class SampleRejected(Exception):
    def __init__(self, code, message, *, tail_check_allowed=False):
        super().__init__(code)
        self.code = code
        self.message = message
        self.tail_check_allowed = tail_check_allowed


class InvalidVoiceProbe(ValueError):
    pass


def read_pcm(path):
    with wave.open(str(path), "rb") as audio:
        sample_count = audio.getnframes()
        if sample_count > MAX_SAMPLE_SECONDS * SAMPLE_RATE:
            raise SampleRejected("voice_sample_duration", "声纹样本超过允许时长。")
        return np.frombuffer(audio.readframes(sample_count), dtype="<i2")


def measure_quality(path):
    return pcm_quality(read_pcm(path))


def voiceprint_configuration(quiet_diarizer=None):
    model_id, revision = configured_speaker_identity()
    quality_version = GUARDED_QUALITY_VERSION
    if quiet_diarizer is not None:
        signature = hashlib.sha256(f"{quality_version}\0{quiet_diarizer.configuration}".encode()).hexdigest()[:32]
        quality_version = QUIET_NATIVE_VERSION_PREFIX + signature
    return {
        "version": 1,
        "model": model_id,
        "model_revision": revision,
        "quality_version": quality_version,
    }


def pcm_quality(samples):
    pcm = samples.astype(np.float32)
    frames = pcm[:pcm.size // FRAME_SAMPLES * FRAME_SAMPLES].reshape(-1, FRAME_SAMPLES)
    active = np.count_nonzero(np.sqrt(np.mean(frames ** 2, axis=1)) >= ACTIVE_FRAME_RMS_FLOOR)
    voiced_ms = int(active) * 20
    if voiced_ms < MIN_VOICED_MS or active < len(frames) * MIN_ACTIVE_FRACTION:
        raise SampleRejected("voice_sample_quiet", "片段的有效语音太少。")
    clipped = float(np.count_nonzero(np.abs(pcm) >= 32760)) / pcm.size
    if clipped > MAX_CLIPPED_FRACTION:
        raise SampleRejected("voice_sample_clipped", "片段中的爆音过多。")
    return voiced_ms, round(active / len(frames) * (1 - clipped), 6)


def reject_multiple_speakers(overlap, turn):
    if overlap:
        raise SampleRejected("voice_sample_overlap", "片段中检测到多人同时讲话。")
    if turn:
        raise SampleRejected("voice_sample_speaker_turn", "片段中检测到多人先后讲话。")


def checked_speech_samples(overlap_detector, pcm, start, end):
    windows, overlap, turn_frames = overlap_detector.inspect_probe(pcm, start, end)
    reject_multiple_speakers(overlap, turn_frames >= MIN_SPEAKER_TURN_FRAMES)
    return speech_samples(windows, start, end)


def speech_samples(windows, start, end):
    return sum((ends - starts).sum() for starts, ends in speech_ranges(windows, start, end))


def write_pcm_wav(file, pcm):
    with wave.open(file, "wb") as sound:
        sound.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        sound.writeframes(pcm.tobytes())


def quiet_confirmation_audio(pcm, start, end):
    floating = pcm.astype(np.float32)
    peak = float(np.max(np.abs(floating)))
    headroom = 32759.0 / max(peak, 1.0)
    if headroom <= 1.0:
        raise SampleRejected("voice_sample_quiet", "片段的有效语音太少。")
    for limit in QUIET_CONFIRMATION_GAIN_LIMITS:
        gain = min(limit, headroom)
        boosted = np.rint(floating * gain).astype("<i2")
        try:
            voiced_ms, quality = pcm_quality(boosted[start:end])
        except SampleRejected as exc:
            if exc.code != "voice_sample_quiet":
                raise
            if gain == headroom:
                break
        else:
            return boosted, voiced_ms, quality
    raise SampleRejected("voice_sample_quiet", "片段的有效语音太少。")


def corroborated_quiet_quality(path, pcm, start, end, overlap_detector, quiet_diarizer, check_parent):
    # Confirm the least amplified copy that meets the PCM requirement. Once
    # corroboration starts, a model rejection ends the attempt at this interval.
    boosted, voiced_ms, quality = quiet_confirmation_audio(pcm, start, end)
    required = max(MIN_VOICED_MS * SAMPLE_RATE // 1000, (end - start + 1) // 2)
    views = (pcm, boosted)
    checks = [overlap_detector.inspect_probe(view, 0, view.size) for view in views]
    overlap = any(hit for _, hit, _ in checks)
    turn = any(frames >= MIN_SPEAKER_TURN_FRAMES for _, _, frames in checks)
    pause = None
    if overlap and not turn and pcm.size <= WINDOW_SAMPLES and all(hit for _, hit, _ in checks):
        pause = shared_pause_before(checks[0][0], checks[1][0], start)
    if check_parent and pause is None and all(hit for _, hit, _ in checks):
        # The tail's 10 s model window can omit the beginning of a merged
        # utterance. Require an independent check of the entire parent first.
        try:
            native_quiet_samples(path, boosted, start, end, required, quiet_diarizer, check_context=True)
        except SampleRejected:
            pass
        else:
            raise SampleRejected("voice_sample_overlap", "片段中检测到多人同时讲话。", tail_check_allowed=True)
    reject_multiple_speakers(overlap and pause is None, turn)
    verified_samples = end - start
    for view, (windows, _, _) in zip(views, checks):
        if pause is not None:
            # Keep the model input intact. A conflict anywhere from the pause
            # through the end of the context still vetoes the entire sample.
            checked_speech_samples(overlap_detector, view, pause, view.size)
        if start == 0 and end == view.size:
            count = speech_samples(windows, start, end)
        else:
            count = checked_speech_samples(overlap_detector, view, start, end)
        verified_samples = min(verified_samples, count)
        if verified_samples < required:
            raise SampleRejected("voice_sample_quiet", "片段的有效语音太少。")
    native = native_quiet_samples(path, boosted, start, end, required, quiet_diarizer, check_context=pause is not None)
    verified_samples = min(verified_samples, native)
    return min(voiced_ms, int(verified_samples) * 1000 // SAMPLE_RATE), quality, pause is not None


def native_quiet_samples(path, boosted, start, end, required, quiet_diarizer, *, check_context):
    start_ms, end_ms = start * 1000 // SAMPLE_RATE, end * 1000 // SAMPLE_RATE
    duration_ms = round(boosted.size * 1000 / SAMPLE_RATE)
    verified_samples = end - start
    with tempfile.NamedTemporaryFile(suffix=".wav") as louder:
        write_pcm_wav(louder, boosted)
        louder.flush()
        for view_path in (path, louder.name):
            tracks = quiet_diarizer.activity(view_path, duration_ms)
            if not tracks or len({row["speaker"] for row in tracks}) != 1:
                raise SampleRejected("voice_sample_quiet", "低音量片段缺少清晰的单人发言。")
            single_ms = sum(max(0, min(right, end_ms) - max(left, start_ms))
                            for left, right, _ in exclusive_intervals(tracks))
            verified_samples = min(verified_samples, single_ms * SAMPLE_RATE // 1000)
            if verified_samples < required:
                raise SampleRejected("voice_sample_quiet", "低音量片段缺少足够的单人发言。")
            if check_context:
                probability, _, _ = quiet_diarizer.voice_probe_scores(view_path, 0, boosted.size)
                reject_multiple_speakers(probability >= NATIVE_SECONDARY_SPEAKER_PROBABILITY, False)
    return verified_samples


def extract_voiceprint(model, path, overlap_detector, probe=None, quiet_diarizer=None, *,
                       check_parent=False, secondary_speaker_model=None):
    import torch

    pcm = read_pcm(path)
    start, end = probe if probe is not None else (0, pcm.size)
    if not 0 <= start < end <= pcm.size:
        raise InvalidVoiceProbe("声纹候选超出了上下文音频范围。")
    if (end - start) * 1000 < MIN_SAMPLE_MS * SAMPLE_RATE:
        raise SampleRejected("voice_sample_duration", "声纹候选片段不足 2.2 秒。")
    sample = pcm[start:end]
    low_level = False
    isolated_prior_overlap = False
    try:
        voiced_ms, quality = pcm_quality(sample)
    except SampleRejected as exc:
        if quiet_diarizer is None or exc.code != "voice_sample_quiet":
            raise
        voiced_ms, quality, isolated_prior_overlap = corroborated_quiet_quality(
            path, pcm, start, end, overlap_detector, quiet_diarizer, check_parent)
        low_level = True
    else:
        speech_samples = checked_speech_samples(overlap_detector, pcm, start, end)
        if speech_samples * 1000 < MIN_VOICED_MS * SAMPLE_RATE:
            raise SampleRejected("voice_sample_quiet", "片段的有效语音太少。")
        if quiet_diarizer is not None:
            tracks = quiet_diarizer.activity(path, round(pcm.size * 1000 / SAMPLE_RATE))
            start_ms = (start * 1000 + SAMPLE_RATE - 1) // SAMPLE_RATE
            end_ms = end * 1000 // SAMPLE_RATE
            overlap, turn = voice_activity_conflicts(tracks, start_ms, end_ms, NATIVE_VOICE_CONFLICT_MS)
            reject_multiple_speakers(overlap, turn)
    if quiet_diarizer is not None:
        contextual, isolated, turn = quiet_diarizer.voice_probe_scores(path, start, end)
        reject_multiple_speakers(max(contextual, isolated) >= NATIVE_SECONDARY_SPEAKER_PROBABILITY,
                                 turn >= NATIVE_SECONDARY_SPEAKER_PROBABILITY)
    with ExitStack() as files:
        if sample.size != pcm.size:
            cropped = files.enter_context(tempfile.NamedTemporaryFile(suffix=".wav"))
            write_pcm_wav(cropped, sample)
            cropped.flush()
            path = cropped.name
        if secondary_speaker_model is not None and hasattr(secondary_speaker_model, "embed_wav_with_primary"):
            with torch.inference_mode():
                result = model.inference(str(path), model=model.spk_model, kwargs=dict(model.spk_kwargs))
            value = result[0]["spk_embedding"].detach().reshape(-1).to(dtype=torch.float32, device="cpu")
            norm = torch.linalg.vector_norm(value).item()
            if value.numel() != CAM_DIMENSIONS or not math.isfinite(norm) or norm <= 0:
                raise RuntimeError("invalid CAM++ output")
            embedding_list = secondary_speaker_model.embed_wav_with_primary(str(path), value / norm)
            return {
                **voiceprint_configuration(quiet_diarizer),
                "quality": quality,
                "voiced_ms": voiced_ms,
                "low_level": low_level,
                "isolated_prior_overlap": isolated_prior_overlap,
                "confirmation_guard": quiet_diarizer is not None,
                "embedding": embedding_list,
            }
        if secondary_speaker_model is not None and hasattr(secondary_speaker_model, "embed_wav"):
            embedding_list = secondary_speaker_model.embed_wav(str(path))
            return {
                **voiceprint_configuration(quiet_diarizer),
                "quality": quality,
                "voiced_ms": voiced_ms,
                "low_level": low_level,
                "isolated_prior_overlap": isolated_prior_overlap,
                "confirmation_guard": quiet_diarizer is not None,
                "embedding": embedding_list,
            }
        with torch.inference_mode():
            result = model.inference(str(path), model=model.spk_model, kwargs=dict(model.spk_kwargs))
            second_result = (
                secondary_speaker_model.generate(input=str(path))
                if secondary_speaker_model is not None else None
            )
    value = result[0]["spk_embedding"].detach().reshape(-1).to(dtype=torch.float32, device="cpu")
    norm = torch.linalg.vector_norm(value).item()
    if value.numel() != CAM_DIMENSIONS or not math.isfinite(norm) or norm <= 0:
        raise RuntimeError("invalid CAM++ output")
    embedding = value / norm
    if second_result is not None:
        raw_second = second_result[0]["spk_embedding"]
        second_tensor = (
            raw_second.detach().reshape(-1).to(dtype=torch.float32, device="cpu")
            if hasattr(raw_second, "detach") else torch.as_tensor(raw_second, dtype=torch.float32).reshape(-1)
        )
        second_norm = torch.linalg.vector_norm(second_tensor).item()
        if second_tensor.numel() != CAM_DIMENSIONS or not math.isfinite(second_norm) or second_norm <= 0:
            raise RuntimeError("invalid secondary CAM++ output")
        embedding = torch.cat([embedding, second_tensor / second_norm], dim=0) / math.sqrt(2.0)
    return {
        **voiceprint_configuration(quiet_diarizer),
        "quality": quality,
        "voiced_ms": voiced_ms,
        "low_level": low_level,
        "isolated_prior_overlap": isolated_prior_overlap,
        "confirmation_guard": quiet_diarizer is not None,
        "embedding": embedding.tolist(),
    }
