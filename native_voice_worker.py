"""Run the published NeMo diarization ABI in Recorder's private worker process."""

import ctypes as c
import json
import os
import socket
import sys
import wave
from collections import Counter
from contextlib import contextmanager
from typing import NamedTuple

import numpy as np


RATE = 16000
MAX_SAMPLES = RATE * 12
MAX_REQUEST_BYTES = 16 << 10
MAX_SEGMENTS = 12000
OVERLAP_WINDOW_MS = 200
MIN_COMBINED_OVERLAP = 0.50
NATIVE_SECONDARY_SPEAKER_PROBABILITY = 0.60
PAIR_PAUSE = RATE * 300 // 1000
MIN_VOICED_MS = 1800


class ModelConfig(c.Structure):
    # Stable size-prefixed C ABI from the installed NeMo Speech SDK.
    _fields_ = [
        ("size", c.c_size_t), ("model_path", c.c_char_p), ("gpu", c.c_int32), ("preset", c.c_char_p),
        ("chunk_frames", c.c_int32), ("right_context_frames", c.c_int32), ("left_context_frames", c.c_int32),
        ("fifo_frames", c.c_int32), ("spkcache_frames", c.c_int32), ("update_period_frames", c.c_int32),
    ]


class Segment(c.Structure):
    _fields_ = [("start", c.c_double), ("end", c.c_double), ("speaker", c.c_int32)]


def read_pcm(audio):
    with wave.open(audio, "rb") as source:
        count = source.getnframes()
        if ((source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, RATE)
                or not 0 < count <= MAX_SAMPLES):
            raise ValueError("invalid voiceprint PCM input")
        data = source.readframes(count)
        if len(data) != count * 2:
            raise ValueError("incomplete voiceprint PCM input")
    return np.frombuffer(data, dtype="<i2")


def probe_frames(scores, context_left, start, end, frame_ms):
    frame_samples = RATE * frame_ms // 1000
    centers = context_left + (np.arange(len(scores)) + 0.5) * frame_samples
    inside = scores[(start <= centers) & (centers < end)]
    window_frames = (OVERLAP_WINDOW_MS + frame_ms - 1) // frame_ms
    if len(inside) < window_frames:
        raise ValueError("insufficient diarization frames inside the voiceprint probe")
    return inside, window_frames


def overlap_means(inside, width):
    second = np.partition(inside, -2, axis=1)[:, -2]
    return np.convolve(second, np.full(width, 1 / width), mode="valid")


def peak_second_speaker(scores, context_left, start, end, frame_ms):
    inside, width = probe_frames(scores, context_left, start, end, frame_ms)
    return round(float(overlap_means(inside, width).max()), 5)


def sustained_leaders(inside, width):
    # A turn needs two distinct tracks that each lead continuously. Ties and
    # changes of leader interrupt a run. IDs never transfer between passes.
    runner_up = np.partition(inside, -2, axis=1)[:, -2]
    leading = np.where(inside > runner_up[:, None], inside, 0.0)
    runs = np.lib.stride_tricks.sliding_window_view(leading, width, axis=0)
    return runs.min(axis=-1).max(axis=0)


def sustained_turn_score(inside, width):
    return float(np.partition(sustained_leaders(inside, width), -2)[-2])


class TrackLead(NamedTuple):
    speaker: int
    mean: float
    margin: float
    sustained: float

    def confident(self):
        return self.margin > 0 and min(self.mean, self.sustained) >= NATIVE_SECONDARY_SPEAKER_PROBABILITY

    def stronger_than(self, other):
        return self.margin > other.margin and self.sustained > other.sustained


def pair_leads(scores, first_end, second_end, frame_ms):
    def lead(left, right):
        inside, width = probe_frames(scores, 0, left, right, frame_ms)
        means = inside.mean(axis=0)
        leader = int(means.argmax())
        mean = float(means[leader])
        margin = mean - float(np.partition(means, -2)[-2])
        return TrackLead(leader, mean, margin, float(sustained_leaders(inside, width)[leader]))

    return lead(0, first_end), lead(first_end + PAIR_PAUSE, second_end)


def distinct_majorities(segments, first_ms, second_ms):
    from speaker_tracks import exclusive_intervals, parse_activity

    intervals = list(exclusive_intervals(parse_activity(segments, second_ms)))
    leaders = []
    for start, end in ((0, first_ms), (first_ms + PAIR_PAUSE * 1000 // RATE, second_ms)):
        votes = Counter()
        for left, right, speaker in intervals:
            votes[speaker] += max(0, min(end, right) - max(start, left))
        if not votes or max(votes.values()) * 2 <= end - start:
            return False
        leaders.append(votes.most_common(1)[0][0])
    return leaders[0] != leaders[1]


def voice_probe_scores(context, start, end, frame_ms, isolated=None):
    """Return context overlap, corroborated crop overlap and crop turn scores."""
    inside, width = probe_frames(context, 0, start, end, frame_ms)
    contextual = overlap_means(inside, width)
    original_peak = round(float(contextual.max()), 5)
    if isolated is None:
        return original_peak, 0.0, 0.0

    # Both grids start at the first frame center inside the probe (within
    # half a frame of each other). Ignore unmatched frames at the far end.
    exact, _ = probe_frames(isolated, 0, 0, end - start, frame_ms)
    cropped = overlap_means(exact, width)
    shared = min(len(contextual), len(cropped))
    # A short crop can create a spurious second speaker. The two views must
    # give overlap at least half the probability mass in the same 200 ms.
    supported = (contextual[:shared] + cropped[:shared]) / 2 >= MIN_COMBINED_OVERLAP
    crop_peak = float(cropped[:shared][supported].max(initial=0))
    return original_peak, crop_peak, sustained_turn_score(exact, width)


class DiarizationModel:
    def __init__(self, library, weights):
        sdk = c.CDLL(library)
        handle = c.c_void_p
        count_pointer = c.POINTER(c.c_size_t)

        def bind(name, result, *arguments):
            function = getattr(sdk, "nemo_speech_diar_" + name)
            function.restype, function.argtypes = result, arguments
            return function

        create = bind("create", c.c_int32, c.POINTER(ModelConfig), c.POINTER(handle))
        self.destroy = bind("destroy", None, handle)
        self.open_stream = bind("stream_open", c.c_int32, handle, c.POINTER(handle))
        self.push = bind("stream_push_f32", c.c_int32, handle, c.POINTER(c.c_float), c.c_size_t, c.c_int32)
        self.finish = bind("stream_finish", c.c_int32, handle)
        self.close_stream = bind("stream_close", None, handle)
        self.segments = bind("segments", c.c_int32, handle, handle, c.POINTER(Segment), c.c_size_t, count_pointer)
        self.offline = bind("offline_f32", c.c_int32, handle, c.POINTER(c.c_float), c.c_size_t, c.c_int32, c.POINTER(handle))
        self.frame_count = bind("frame_count", c.c_int64, handle)
        self.retained_start = bind("frame_probs_start", c.c_int64, handle)
        self.frame_probs = bind("frame_probs", c.c_int32, handle, c.POINTER(c.c_float), c.c_size_t)
        speaker_count = bind("num_speakers", c.c_int32, handle)
        frame_seconds = bind("seconds_per_frame", c.c_double, handle)
        self.model = handle()
        options = ModelConfig(size=c.sizeof(ModelConfig), model_path=os.fsencode(weights), gpu=-1,
                              preset=b"v3-offline", left_context_frames=-1)
        self.require_success(create(c.byref(options), c.byref(self.model)))
        self.speakers = speaker_count(self.model)
        self.frame_ms = round(frame_seconds(self.model) * 1000)
        if not 2 <= self.speakers <= 8 or self.frame_ms not in (10, 80):
            self.close()
            raise ValueError("unsupported diarization model frame cadence")

    @staticmethod
    def require_success(status):
        if status != 0:
            raise RuntimeError("native diarization failed")

    @contextmanager
    def _run(self, samples, *, full_attention):
        if not 0 < len(samples) <= MAX_SAMPLES:
            raise ValueError("invalid voiceprint context length")
        pcm = samples.astype(np.float32) / 32768
        pointer = pcm.ctypes.data_as(c.POINTER(c.c_float))
        stream = c.c_void_p()
        if full_attention:
            self.require_success(self.offline(self.model, pointer, pcm.size, RATE, c.byref(stream)))
        else:
            self.require_success(self.open_stream(self.model, c.byref(stream)))
        try:
            if not full_attention:
                self.require_success(self.push(stream, pointer, pcm.size, RATE))
                self.require_success(self.finish(stream))
            yield stream
        finally:
            self.close_stream(stream)

    def activity(self, audio):
        return self._activity(read_pcm(audio))

    def _activity(self, samples):
        with self._run(samples, full_attention=False) as stream:
            count = c.c_size_t()
            self.require_success(self.segments(stream, None, None, 0, c.byref(count)))
            if count.value > MAX_SEGMENTS:
                raise ValueError("too many voiceprint intervals")
            segments = (Segment * count.value)()
            self.require_success(self.segments(stream, None, segments, len(segments), c.byref(count)))
            return {"segments": [{"start": item.start, "end": item.end, "speaker": item.speaker}
                                 for item in segments]}

    def probabilities(self, samples, *, full_attention):
        with self._run(samples, full_attention=full_attention) as stream:
            frames = self.frame_count(stream)
            frame_samples = self.frame_ms * RATE // 1000
            # The encoder may emit a padded frame after the last PCM sample.
            maximum = (len(samples) + frame_samples - 1) // frame_samples + 1
            if not 0 < frames <= maximum or self.retained_start(stream) != 0:
                raise ValueError("unexpected diarization frame count")
            scores = np.empty((frames, self.speakers), dtype=np.float32)
            self.require_success(self.frame_probs(stream, scores.ctypes.data_as(c.POINTER(c.c_float)), scores.size))
            if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
                raise ValueError("invalid diarization probabilities")
            return scores

    def confirmation_conflict(self, audio, split):
        samples = read_pcm(audio)
        first, second = samples[:split], samples[split:]
        pause = np.zeros(PAIR_PAUSE, dtype=samples.dtype)
        pair = np.concatenate((first, pause, second))
        anchor, candidate = pair_leads(self.probabilities(pair, full_attention=True), len(first), len(pair),
                                       self.frame_ms)
        if not candidate.confident() or anchor.margin <= 0:
            return False
        # A brief, weak opening syllable can be absorbed into the longer track.
        # Only compare the strength of the evidence across runs, never speaker IDs.
        merged = anchor.speaker == candidate.speaker
        if merged:
            if len(first) * 1000 >= MIN_VOICED_MS * RATE or anchor.mean >= NATIVE_SECONDARY_SPEAKER_PROBABILITY:
                return False
        elif not anchor.confident():
            return False
        reverse = np.concatenate((second, pause, first))
        base, reply = pair_leads(self.probabilities(reverse, full_attention=True), len(second), len(pair),
                                 self.frame_ms)
        if base.speaker == reply.speaker or min(base.margin, reply.margin) <= 0:
            return False
        if merged:
            if not base.confident() or not reply.stronger_than(anchor):
                return False
            # Both candidate-first passes must improve the margin and the
            # uninterrupted lead. Two near-silent predictions are insufficient.
            stream_base, stream_reply = pair_leads(self.probabilities(reverse, full_attention=False),
                                                   len(second), len(pair), self.frame_ms)
            return (stream_base.confident() and stream_base.speaker != stream_reply.speaker
                    and stream_reply.stronger_than(anchor) and max(reply.mean, stream_reply.mean) > 0.5)
        return distinct_majorities(self._activity(pair), len(first) * 1000 // RATE, len(pair) * 1000 // RATE)

    def voice_probe_scores(self, audio, start, end):
        samples = read_pcm(audio)
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(samples):
            raise ValueError("invalid voiceprint probe range")
        context = self.probabilities(samples, full_attention=True)
        isolated = None
        if start != 0 or end != len(samples):
            isolated = self.probabilities(samples[start:end], full_attention=True)
        return voice_probe_scores(context, start, end, self.frame_ms, isolated)

    def close(self):
        self.destroy(self.model)


def main(fd, library, weights):
    with socket.socket(fileno=int(fd)) as connection, connection.makefile("rb") as requests:
        model = DiarizationModel(library, weights)
        try:
            connection.sendall(b"ready\n")
            while line := requests.readline(MAX_REQUEST_BYTES + 1):
                if len(line) > MAX_REQUEST_BYTES or not line.endswith(b"\n"):
                    raise ValueError("invalid worker request")
                request = json.loads(line)
                if isinstance(request, str):
                    result = model.activity(request)
                elif "confirmation_samples" in request:
                    result = model.confirmation_conflict(request["audio"], request["confirmation_samples"])
                else:
                    result = model.voice_probe_scores(request["audio"], request["start"], request["end"])
                connection.sendall(json.dumps(result, allow_nan=False).encode() + b"\n")
        finally:
            model.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
