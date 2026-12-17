import hashlib
import os
from pathlib import Path

import numpy as np

from models import MODEL_DIR


MODEL_SHA256 = "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079"
OVERLAP_QUALITY_VERSION = "pyannote-segmentation-3.0-context-v3"
OVERLAP_UNAVAILABLE = "voice_overlap_unavailable"
WINDOW_SAMPLES = 160000
FRAME_SHIFT_SAMPLES = 270
FIRST_FRAME_CENTER = 991 / 2
MIN_OVERLAP_FRAMES = 12  # About 200 ms of continuous overlap at the model's frame rate.
MIN_MEAN_OVERLAP_PROBABILITY = 0.55
MIN_SPEAKER_TURN_FRAMES = 12
# Require at least 300 ms between the first and last silent frame centers.
QUIET_PAUSE_SAMPLES = 4800


def longest_run(mask):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def second_speaker_run(classes):
    runs = [longest_run(classes == speaker) for speaker in range(1, 4)]
    return sorted(runs)[-2]


def speaker_activity(windows):
    overlap = False
    turn_frames = 0
    for labels in windows:
        overlap |= longest_run(labels >= 4) >= MIN_OVERLAP_FRAMES
        turn_frames = max(turn_frames, second_speaker_run(labels))
    return overlap, turn_frames


def shared_pause_before(original, boosted, start):
    """Return the beginning of the last continuous pause before the probe."""
    if len(original) != 1 or len(boosted) != 1:
        return None
    (centers, raw), = original
    (other_centers, louder), = boosted
    if not np.array_equal(centers, other_centers):
        return None
    silent = (centers < start) & (raw == 0) & (louder == 0)
    edges = np.flatnonzero(np.diff(silent, prepend=False, append=False))
    starts, ends = edges[::2], edges[1::2] - 1
    pauses = starts[centers[ends] - centers[starts] >= QUIET_PAUSE_SAMPLES]
    return int(centers[pauses[-1]]) if pauses.size else None


def has_probable_overlap(scores):
    if len(scores) < MIN_OVERLAP_FRAMES:
        return False
    # The three two-speaker combinations are mutually exclusive.
    probabilities = np.exp(scores[:, 4:]).sum(axis=1)
    kernel = np.full(MIN_OVERLAP_FRAMES, 1 / MIN_OVERLAP_FRAMES)
    means = np.convolve(probabilities, kernel, mode="valid")
    return bool(np.any(means >= MIN_MEAN_OVERLAP_PROBABILITY))


def voice_context(samples, start, end):
    if end - start >= WINDOW_SAMPLES:
        return start, end
    left = max(0, min((start + end - WINDOW_SAMPLES) // 2, samples - WINDOW_SAMPLES))
    return left, min(left + WINDOW_SAMPLES, samples)


def speech_ranges(windows, start, end):
    # Long probes use overlapping model windows. Each owns one half of the
    # probe when counting speech, so the shared region is counted once.
    boundaries = (start, (start + end) // 2, end) if len(windows) == 2 else (start, end)
    for (centers, labels), left, right in zip(windows, boundaries, boundaries[1:]):
        speaking = centers[labels != 0]
        lower = np.maximum(left, np.ceil(speaking - FRAME_SHIFT_SAMPLES / 2)).astype(np.int64)
        upper = np.minimum(right, np.ceil(speaking + FRAME_SHIFT_SAMPLES / 2)).astype(np.int64)
        valid = lower < upper
        yield lower[valid], upper[valid]


class SpeakerOverlapDetector:
    def __init__(self, model_path):
        import onnxruntime as ort

        with open(model_path, "rb") as weights:
            if hashlib.file_digest(weights, "sha256").hexdigest() != MODEL_SHA256:
                raise ValueError("unexpected speaker segmentation snapshot")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])

    def has_overlap(self, pcm):
        tail = max(0, pcm.size - WINDOW_SAMPLES)
        # Voice probes are at most 12 seconds. Two 10-second windows cover longer probes.
        for start in ((0, tail) if tail else (0,)):
            # Classes are silence, each individual speaker, then the three pairs.
            overlap = self.window_classes(pcm[start:start + WINDOW_SAMPLES]) >= 4
            if longest_run(overlap) >= MIN_OVERLAP_FRAMES:
                return True
        return False

    def speaker_turn_frames(self, pcm, start, end):
        return self.probe_activity(pcm, start, end)[1]

    def probe_activity(self, pcm, start, end):
        _, overlap, turn_frames = self.inspect_probe(pcm, start, end)
        return overlap, turn_frames

    def inspect_probe(self, pcm, start, end):
        scores = list(self.probe_scores(pcm, start, end))
        windows = [(centers, values.argmax(axis=1)) for centers, values in scores]
        overlap, turn_frames = speaker_activity(labels for _, labels in windows)
        overlap = overlap or any(has_probable_overlap(values) for _, values in scores)
        return windows, overlap, turn_frames

    def probe_frames(self, pcm, start, end):
        for centers, scores in self.probe_scores(pcm, start, end):
            yield centers, scores.argmax(axis=1)

    def probe_scores(self, pcm, start, end):
        if end - start > WINDOW_SAMPLES:
            # Track IDs may permute between windows. Compare speakers within each window.
            for offset in (start, end - WINDOW_SAMPLES):
                scores = self.window_scores(pcm[offset:offset + WINDOW_SAMPLES])
                centers = offset + np.arange(len(scores)) * FRAME_SHIFT_SAMPLES + FIRST_FRAME_CENTER
                yield centers, scores
            return
        left, right = voice_context(pcm.size, start, end)
        scores = self.window_scores(pcm[left:right])
        centers = left + np.arange(len(scores)) * FRAME_SHIFT_SAMPLES + FIRST_FRAME_CENTER
        inside = (start <= centers) & (centers < end)
        yield centers[inside], scores[inside]

    def window_classes(self, clip):
        return self.window_scores(clip).argmax(axis=-1)

    def window_scores(self, clip):
        audio = np.zeros((1, 1, WINDOW_SAMPLES), dtype=np.float32)
        audio[0, 0, :clip.size] = clip / 32768.0
        (scores,) = self.session.run(["y"], {"x": audio})
        if scores.shape != (1, 589, 7) or not np.isfinite(scores).all():
            raise ValueError("invalid speaker segmentation result")
        frames = np.arange(scores.shape[1]) * FRAME_SHIFT_SAMPLES + FIRST_FRAME_CENTER
        return scores[0, frames < clip.size]


def configured_overlap_detector():
    configured = os.environ.get("RECORDER_VOICE_OVERLAP_MODEL_FILE", "").strip()
    if configured:
        return SpeakerOverlapDetector(Path(configured))
    path = MODEL_DIR / "voice-overlap-pyannote-3.0" / "model.onnx"
    return SpeakerOverlapDetector(path) if path.is_file() else None
