"""Use the original WAV to check both speech onsets and decoded sentences."""

import hashlib
import os
import wave
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from models import MODEL_DIR


REVISION = "silero-v6.3-confirm-v2"
WEIGHTS_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
CONTEXT_SAMPLES = 64
CONFIRMATION_PADDING_MS = 250
MIN_SPEECH_PROBABILITY = 0.10
ONSET_PROBABILITY = 0.50
FRAME_MS = FRAME_SAMPLES * 1000 // SAMPLE_RATE


class SpeechConfirmationError(RuntimeError):
    pass


@dataclass(frozen=True)
class SpeechActivity:
    speaking_ms: np.ndarray
    strong_ms: np.ndarray

    def is_silent_pause(self, options, start_ms, end_ms):
        left = start_ms + CONFIRMATION_PADDING_MS
        right = end_ms - CONFIRMATION_PADDING_MS
        if left >= right:
            return False
        first = self.speaking_ms.searchsorted(left)
        stop = self.speaking_ms.searchsorted(right)
        if first == stop:
            return True
        # An isolated weak pulse between two complete silences cannot establish
        # a new utterance. Preserve a strong frame or any sustained activity.
        minimum = getattr(options, "sil_to_speech_time_thres", None)
        if type(minimum) is not int or minimum <= 0 or speech_in_interval(self.strong_ms, left, right):
            return False
        onset = self.speaking_ms[first] - FRAME_MS // 2
        offset = self.speaking_ms[stop - 1] + FRAME_MS // 2
        return (offset - onset < minimum and onset - left >= options.max_end_silence_time
                and right - offset >= options.max_end_silence_time)

    def recover_starts(self, intervals, options):
        """Extend only detected intervals whose onset cuts through continuous speech."""
        if not intervals or not self.strong_ms.size:
            return intervals
        active = self.speaking_ms
        run_starts = np.r_[0, np.flatnonzero(np.diff(active) > FRAME_MS) + 1]
        previous_end = 0
        recovered = []
        for start, end in intervals:
            boundary = active.searchsorted(start)
            if (0 < boundary < active.size and active[boundary] - active[boundary - 1] == FRAME_MS
                    and active[boundary] < end):
                first = run_starts[run_starts.searchsorted(boundary, side="right") - 1]
                onset = max(previous_end, int(active[first]) - FRAME_MS // 2)
                strong_frames = self.strong_ms.searchsorted(start) - self.strong_ms.searchsorted(onset)
                proposed = max(previous_end, onset - options.lookback_time_start_point)
                if (start - onset >= options.max_end_silence_time
                        and strong_frames * FRAME_MS >= options.sil_to_speech_time_thres
                        and end - proposed <= options.max_single_segment_time):
                    start = proposed
            recovered.append([start, end])
            previous_end = end
        return recovered


class OnsetCheckedVAD:
    """Adapt FunASR's VAD output before the shared ASR and speaker pass."""

    def __init__(self, detector, activity):
        self.detector = detector
        self.activity = activity

    def parameters(self):
        return self.detector.parameters()

    def inference(self, **kwargs):
        results, metadata = self.detector.inference(**kwargs)
        row, = results  # Recorder sends exactly one WAV per inference request.
        intervals = self.activity.recover_starts(row["value"], self.detector.vad_opts)
        return [dict(row, value=intervals)], metadata


def with_onset_check(model, activity):
    if not activity.strong_ms.size:
        return model
    # Keep per-recording frame data off the resident model. Share the weights.
    request = copy(model)
    request.vad_model = OnsetCheckedVAD(model.vad_model, activity)
    return request


class SpeechConfirmation:
    def __init__(self, weights):
        import onnxruntime as ort

        try:
            with weights.open("rb") as file:
                weights_digest = hashlib.file_digest(file, "sha256").hexdigest()
        except OSError:
            raise SpeechConfirmationError("转录语音复核无法读取模型文件。") from None
        if weights_digest != WEIGHTS_SHA256:
            raise SpeechConfirmationError("转录语音复核模型与固定版本不一致。")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])

    def activity(self, path):
        with wave.open(str(path), "rb") as audio:
            pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
        samples = pcm.astype(np.float32) / 32768
        padded = np.pad(samples, (CONTEXT_SAMPLES, (-samples.size) % FRAME_SAMPLES))
        state = np.zeros((2, 1, 128), dtype=np.float32)
        rate = np.array(SAMPLE_RATE, dtype=np.int64)
        probabilities = []
        for offset in range(0, samples.size, FRAME_SAMPLES):
            audio_frame = padded[None, offset:offset + FRAME_SAMPLES + CONTEXT_SAMPLES]
            posterior, state = self.session.run(None, {"input": audio_frame, "state": state, "sr": rate})
            probabilities.append(posterior.item())
        frame_ms = np.arange(len(probabilities)) * FRAME_MS + FRAME_MS // 2
        scores = np.asarray(probabilities)
        return SpeechActivity(frame_ms[scores >= MIN_SPEECH_PROBABILITY], frame_ms[scores >= ONSET_PROBABILITY])


def has_speech(speaking_ms, segment):
    left = segment["start_ms"] - CONFIRMATION_PADDING_MS
    right = segment["end_ms"] + CONFIRMATION_PADDING_MS
    return speech_in_interval(speaking_ms, left, right)


def speech_in_interval(speaking_ms, left, right):
    index = speaking_ms.searchsorted(left)
    return index < speaking_ms.size and speaking_ms[index] < right


def configured_speech_confirmation():
    weights = os.environ.get("RECORDER_TRANSCRIPT_VAD_FILE", "").strip()
    if weights:
        return SpeechConfirmation(Path(weights))
    default = MODEL_DIR / "transcript-vad-silero-v6.3" / "silero_vad.onnx"
    return SpeechConfirmation(default) if default.is_file() else None
