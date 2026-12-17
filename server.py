import argparse
import json
import math
import os
import re
import signal
import sys
import tempfile
import threading
import time
import wave
from copy import copy
from datetime import datetime, timezone
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from prometheus_client import CONTENT_TYPE_LATEST

from aliyun_asr import AliyunASRError, aliyun_asr_enabled, configured_aliyun_model, transcribe_wav_aliyun
from inference_metrics import InferenceMetrics, bearer_matches, may_scrape, request_outcome
from models import (OPTIONS, ModelSnapshotMismatch, ModelSnapshotMissing, configured_asr_language,
                    configured_asr_snapshot, configured_speaker_identity, configured_speaker_snapshot,
                    load_model, load_qwen3_asr_model, load_secondary_speaker_model, model_components, prepare)
from multilingual import clean_asr_text
from native_diarization import MAX_RECORDING_SECONDS, MAX_WINDOW_MS, SpeakerDiarizationError, configured_speaker_diarizers
from sentence_turns import recover_short_turns, split_sentence_at_silence
from speaker_overlap import OVERLAP_UNAVAILABLE, configured_overlap_detector
from speaker_tracks import attribute_transcript, simultaneous_intervals
from speakers import DEFAULT_CLUSTERING
from speech_confirmation import (REVISION as SPEECH_CONFIRMATION_REVISION, SpeechConfirmationError,
                                 configured_speech_confirmation, has_speech, speech_in_interval, with_onset_check)
from voiceprint import (MAX_SAMPLE_SECONDS, MIN_SAMPLE_MS, SAMPLE_RATE, InvalidVoiceProbe,
                        SampleRejected, extract_voiceprint, voiceprint_configuration)
from voice_match import configured_voice_cohort, cosine_scores
from voice_scoring import DEFAULT_AS_NORM_TOP_K


DEFAULT_MAX_SECONDS = 3600
MAX_OVERLAP_REVIEW_SECONDS = 12
MIN_OVERLAP_EVENT_MS = 200
OVERLAP_REVIEW_UNAVAILABLE = "overlap_review_unavailable"
OVERLAP_REVIEW_NOTICE = "同时讲话检测暂不可用。"
VOICE_OVERLAP_NOTICE = "声纹质检模型未就绪，请联系管理员检查推理配置。"
METRICS_TOKEN = os.environ.get("RECORDER_INFERENCE_METRICS_TOKEN", "")
BYTES_PER_SECOND = 32000
MAX_ALIGNMENT_METADATA_BYTES = 8 << 20
MAX_ALIGNMENT_SEGMENTS = 64_000
MODEL_WAIT_SECONDS = 1.0
TRACEPARENT = re.compile(r"00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}")
INFERENCE_OPERATIONS = {
    "/v1/transcribe": "transcribe",
    "/v1/recording-speakers": "recording_speakers",
    "/v1/overlap-review": "overlap_review",
    "/v1/voiceprint": "voiceprint",
    "/v1/voice-confirmation": "voice_confirmation",
    "/v1/voice-match": "voice_match",
}
_service_log = None
_log_lock = threading.Lock()


class InferenceError(Exception):
    def __init__(self, status, code, message):
        super().__init__(code)
        self.status, self.code, self.message = status, code, message
        self.receipt = None


def log(event, level="info", **fields):
    line = json.dumps({
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "service": "recorder-inference",
        "event": event,
        "level": level,
        **fields,
    }, ensure_ascii=False)
    with _log_lock:
        print(line, file=_service_log, flush=True)


def configure_service_logging():
    global _service_log
    sys.stdout.flush()
    sys.stderr.flush()
    # Retain Recorder's structured log sink before model libraries can write
    # directly to either standard stream, including from native code.
    _service_log = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    with open(os.devnull, "wb") as discard:
        os.dup2(discard.fileno(), sys.stdout.fileno())
        os.dup2(discard.fileno(), sys.stderr.fileno())


class InferenceHTTPServer(ThreadingHTTPServer):
    def handle_error(self, _request, _client_address):
        log("inference_handler_failed", "error", error_code="inference_http_handler_failed",
            error_message="无法处理推理服务的 HTTP 请求。", error_type=type(sys.exception()).__name__)


def correlation_fields(headers):
    identifiers = {
        key: value
        for key, header, pattern in (
            ("job_id", "X-Job-ID", r"[0-9a-f]{32}"),
            ("inference_call_id", "X-Inference-Call-ID", r"[A-Z2-7]{26}"),
            ("recording_session_id", "X-Recording-Session-ID", r"[0-9a-f]{32}"),
        )
        if re.fullmatch(pattern, value := headers.get(header, ""))
    }
    parent = TRACEPARENT.fullmatch(headers.get("traceparent", ""))
    if parent and all(int(identifier, 16) for identifier in parent.groups()):
        identifiers["trace_id"], identifiers["parent_span_id"] = parent.groups()
    return identifiers


def configured_max_audio_seconds():
    seconds = int(os.environ.get("RECORDER_MAX_AUDIO_SECONDS", str(DEFAULT_MAX_SECONDS)))
    if seconds <= 0:
        raise ValueError("audio limit must be positive")
    return seconds


def wav_duration(path, max_seconds=DEFAULT_MAX_SECONDS):
    try:
        with wave.open(str(path), "rb") as audio:
            if (audio.getframerate(), audio.getsampwidth(), audio.getnchannels()) != (16000, 2, 1):
                raise wave.Error("unexpected audio format")
            frames = audio.getnframes()
            if not 0 < frames <= max_seconds * 16000:
                raise InferenceError(422, "invalid_duration", "录音为空或超过推理时长上限。")
            audio.setpos(frames - 1)
            if len(audio.readframes(1)) != 2:
                raise wave.Error("truncated PCM data")
            return round(frames * 1000 / 16000)
    except (EOFError, wave.Error) as exc:
        raise InferenceError(422, "invalid_wav", "推理需要有效的 16 kHz 单声道 PCM WAV。") from exc


def voice_probe(headers):
    values = headers.get_all("X-Voice-Probe", [])
    if not values:
        return None
    if len(values) != 1 or not re.fullmatch(r"[0-9]{1,6}:[0-9]{1,6}", values[0]):
        raise InferenceError(400, "invalid_voice_probe", "声纹候选采样范围无效。")
    return tuple(map(int, values[0].split(":")))


def review_confirmation(diarizer, path, headers):
    # Two raw excerpts, confirmation first. Only the private worker inserts
    # silence. The pair must never reach the embedding model.
    wav_duration(path, 10)
    with wave.open(str(path), "rb") as audio:
        count = audio.getnframes()
    values = headers.get_all("X-Voice-Confirmation-Samples", [])
    split = int(values[0]) if len(values) == 1 and re.fullmatch(r"[0-9]{1,5}", values[0]) else 0
    # Three 80 ms frames support the worker's 200 ms sustained-lead test.
    if not (3 * 80 * SAMPLE_RATE // 1000 <= split <= 5 * SAMPLE_RATE and
            MIN_SAMPLE_MS * SAMPLE_RATE // 1000 <= count - split <= 5 * SAMPLE_RATE):
        raise InvalidVoiceProbe("标注发言与备选样本的长度无效。")
    if diarizer is None:
        raise InferenceError(503, OVERLAP_UNAVAILABLE, VOICE_OVERLAP_NOTICE)
    try:
        conflict = diarizer.confirmation_conflict(path, split)
    except SpeakerDiarizationError as exc:
        raise InferenceError(503, OVERLAP_UNAVAILABLE, VOICE_OVERLAP_NOTICE) from exc
    return {**voiceprint_configuration(diarizer), "confirmation_revision": 2, "conflict": conflict}


def _sentences(result, duration_ms, speech_present):
    # FunASR omits an utterance when VAD found audio but the decoder emitted no text.
    if isinstance(result, list) and not result:
        raise InferenceError(422, "no_speech", "录音中没有检测到可转录的语音。")
    if not isinstance(result, list) or len(result) != 1 or not isinstance(result[0], dict):
        raise InferenceError(502, "invalid_model_result", "模型未返回可用的转录结果。")
    document = result[0]
    rows = document.get("sentence_info")
    if not rows:
        raw_doc_text = str(document.get("text") or "").strip()
        cleaned_doc_text, _ = clean_asr_text(raw_doc_text)
        if not cleaned_doc_text:
            raise InferenceError(422, "no_speech", "录音中没有检测到可转录的语音。")
        timestamps = document.get("timestamp")
        if isinstance(timestamps, list) and timestamps and all(
                isinstance(pair, (list, tuple)) and len(pair) == 2 for pair in timestamps):
            rows = [{
                "start": int(timestamps[0][0]),
                "end": int(timestamps[-1][1]),
                "sentence": raw_doc_text,
                "spk": None,
                "timestamp": timestamps,
            }]
        else:
            raise InferenceError(502, "missing_timestamps", "模型没有返回句子时间戳。")
    if not isinstance(rows, list) or not rows:
        raise InferenceError(502, "missing_timestamps", "模型没有返回句子时间戳。")
    segments = []
    for row in rows:
        try:
            start, end = int(row["start"]), int(row["end"])
            raw_content = str(row.get("sentence") or row.get("text") or "").strip()
            content, detected_language = clean_asr_text(raw_content)
            speaker = None if row.get("spk") is None else str(int(row["spk"]))
        except (TypeError, ValueError, OverflowError, AttributeError, KeyError) as exc:
            raise InferenceError(502, "invalid_timestamps", "模型返回了无效的转录时间戳。") from exc
        if not content:
            continue
        # Timestamp heads use discrete audio frames. Clip rounding at the end of WAV.
        if end > duration_ms and end <= duration_ms + 120:
            end = duration_ms
        if start < 0 or end <= start or end > duration_ms:
            raise InferenceError(502, "invalid_timestamps", "模型时间戳超出了音频范围。")
        score = row.get("confidence")
        if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            score = None
        segment = {"start_ms": start, "end_ms": end, "text": content, "speaker_local_id": speaker, "confidence": score}
        if detected_language and detected_language != "nospeech":
            segment["language"] = detected_language
        if speech_present is not None and not speech_present(segment):
            continue
        segments.append((segment, row))
    if not segments:
        raise InferenceError(422, "no_speech", "录音中没有检测到可转录的语音。")
    return segments


def normalize(result, duration_ms, *, sentence_silence_ms=0, pause_is_silent=None, speech_present=None):
    sentences = _sentences(result, duration_ms, speech_present)
    return _normalize_sentences(sentences, sentence_silence_ms, pause_is_silent)


def _normalize_sentences(sentences, silence_ms=0, pause_is_silent=None):
    segments = []
    for segment, row in sentences:
        if silence_ms and pause_is_silent is not None:
            segments.extend(split_sentence_at_silence(segment, row.get("raw_text"), row.get("timestamp"),
                                                      silence_ms, pause_is_silent))
        else:
            segments.append(segment)
    return sorted(segments, key=lambda segment: (segment["start_ms"], segment["end_ms"]))


def _decode_clip(model, path, confirmation, strong_ms, start, end):
    if not speech_in_interval(strong_ms, start, end):
        return None
    # Recompute speech frames relative to the excerpt, using the unwrapped VAD.
    try:
        with wave.open(str(path), "rb") as source, tempfile.NamedTemporaryFile(suffix=".wav") as clip:
            source.setpos(start * SAMPLE_RATE // 1000)
            with wave.open(clip, "wb") as output:
                output.setparams(source.getparams())
                output.writeframes(source.readframes((end - start) * SAMPLE_RATE // 1000))
            clip.flush()
            activity = confirmation.activity(clip.name)
            result = with_onset_check(model, activity).generate(input=clip.name, **OPTIONS)
            rows = normalize(result, end - start)
    except InferenceError:
        return None
    except Exception:
        # Clip recovery is optional. A model failure must not lose the first pass.
        log("short_turn_clip_unavailable", level="warning")
        return None
    if len(rows) != 1:
        return None
    row = rows[0]
    if not speech_in_interval(activity.strong_ms, row["start_ms"], row["end_ms"]):
        return None
    return dict(row, start_ms=start + row["start_ms"], end_ms=start + row["end_ms"])


def _decode_options(extra=None):
    asr = configured_asr_snapshot()
    if asr.needs_punc:
        options = dict(OPTIONS)
    else:
        options = {
            "batch_size_s": OPTIONS["batch_size_s"],
            "language": configured_asr_language(),
            "use_itn": True,
            "merge_vad": False,
            "output_timestamp": True,
        }
    if extra:
        options.update(extra)
    return options


def _decode(model, path, duration_ms, speech_confirmation, *, whole_recording, short_review):
    options = _decode_options()
    silence_ms = 0
    pause_is_silent = speech_present = None
    if speech_confirmation is not None:
        activity = speech_confirmation.activity(path)
        speech_present = partial(has_speech, activity.speaking_ms)
        if whole_recording or short_review is not None:
            vad_options = getattr(getattr(model, "vad_model", None), "vad_opts", None)
            threshold = getattr(vad_options, "max_end_silence_time", None)
            if type(threshold) is int and threshold > 0:
                silence_ms = threshold
                options = _decode_options({"return_raw_text": True})
                if whole_recording:
                    pause_is_silent = partial(activity.is_silent_pause, vad_options)
    decoder = with_onset_check(model, activity) if speech_confirmation is not None else model
    output = decoder.generate(input=str(path), **options)
    if short_review is None or not silence_ms:
        segments = normalize(output, duration_ms, sentence_silence_ms=silence_ms,
                             pause_is_silent=pause_is_silent, speech_present=speech_present)
        return segments, None

    sentences = _sentences(output, duration_ms, speech_present)
    decode_clip = partial(_decode_clip, model, path, speech_confirmation, activity.strong_ms)
    try:
        turns = recover_short_turns(sentences, silence_ms, partial(short_review.activity, path, duration_ms), decode_clip)
    except SpeakerDiarizationError:
        # A supplementary check must not discard an already valid transcript.
        log("short_turn_review_unavailable", level="warning")
        turns = None
    if turns is not None:
        return turns, short_review.short_turn_configuration
    return _normalize_sentences(sentences), None


def transcribe(model, path, diarizer=None, max_seconds=DEFAULT_MAX_SECONDS, recording_ms=0, *,
               speech_confirmation=None, qwen3_asr_model=None):
    duration_ms = wav_duration(path, max_seconds)
    started = time.monotonic()
    components = model_components()
    if speech_confirmation is not None:
        vad, revision = components["vad_model"]
        components["vad_model"] = (vad, f"{revision}+{SPEECH_CONFIRMATION_REVISION}")
    whole_recording = diarizer is not None and recording_ms > MAX_WINDOW_MS and diarizer.use_recording(recording_ms, max_seconds)
    short_review = None
    if diarizer is not None and diarizer.mode == "recording" and not whole_recording:
        # Only the complete, uninterrupted final WAV can be relabeled here.
        # The gateway rounds up fractional milliseconds. Preview omits the header.
        if duration_ms <= recording_ms <= min(duration_ms + 1, MAX_WINDOW_MS):
            short_review = diarizer
        model = copy(model)
        model.cb_model = partial(model.cb_model, merge_fragments=True)
        diarizer = None
    clustering = DEFAULT_CLUSTERING
    if diarizer is not None:
        clustering = diarizer.recording_configuration if whole_recording else diarizer.configuration
    qwen3_attributed = False
    try:
        if aliyun_asr_enabled():
            try:
                segments = transcribe_wav_aliyun(path, duration_ms)
                if not segments:
                    raise InferenceError(422, "no_speech", "未检测到可转录的语音内容。")
                components["model"] = (f"aliyun/{configured_aliyun_model()}", "realtime-v2")
                components.pop("punc_model", None)
                reviewed = None
            except AliyunASRError as exc:
                log("aliyun_asr_fallback_to_local", level="warning", detail=str(exc))
                segments, reviewed = _decode(model, path, duration_ms, speech_confirmation,
                                             whole_recording=whole_recording, short_review=short_review)
        elif qwen3_asr_model is not None:
            tracks = None
            if diarizer is not None and not whole_recording:
                try:
                    tracks = diarizer.activity(path, duration_ms)
                except SpeakerDiarizationError as exc:
                    raise InferenceError(502, "speaker_diarization_failed", str(exc)) from exc
            segments = qwen3_asr_model.transcribe_wav(
                path,
                duration_ms,
                tracks=tracks,
                speech_confirmation=speech_confirmation,
                language=configured_asr_language(),
            )
            if not segments:
                raise InferenceError(422, "no_speech", "未检测到可转录的语音内容。")
            qwen3_attributed = True
            reviewed = None
        else:
            segments, reviewed = _decode(model, path, duration_ms, speech_confirmation,
                                         whole_recording=whole_recording, short_review=short_review)
        if reviewed is not None:
            clustering = reviewed
    except InferenceError as exc:
        if exc.code == "no_speech":
            exc.receipt = transcript_receipt(components, clustering, started, [])
        raise
    # When using recording-wide alignment, the Go worker merges local FunASR
    # labels first and persists the configuration after alignment.
    if diarizer is not None and not whole_recording and not qwen3_attributed:
        try:
            tracks = diarizer.activity(path, duration_ms)
        except SpeakerDiarizationError as exc:
            raise InferenceError(502, "speaker_diarization_failed", str(exc)) from exc
        segments = attribute_transcript(segments, tracks)
    return transcript_receipt(components, clustering, started, segments)


def transcript_receipt(components, clustering, started, segments):
    return {
        "version": 1,
        "model": components["model"][0],
        "model_revision": components["model"][1],
        "parameters": {"components": components, "speaker_clustering": clustering, **OPTIONS},
        "processing_ms": round((time.monotonic() - started) * 1000),
        "segments": segments,
    }


def align_recording(diarizer, path, metadata, max_seconds):
    duration_ms = wav_duration(path, min(max_seconds, MAX_RECORDING_SECONDS))
    try:
        segments = json.loads(metadata)
        if not isinstance(segments, list) or not 0 < len(segments) <= MAX_ALIGNMENT_SEGMENTS:
            raise ValueError("invalid segment count")
        for row in segments:
            if not isinstance(row, dict) or row.keys() != {"start_ms", "end_ms", "speaker_local_id"}:
                raise ValueError("invalid segment fields")
            start, end, speaker = row["start_ms"], row["end_ms"], row["speaker_local_id"]
            if (type(start) is not int or type(end) is not int or not 0 <= start < end <= duration_ms
                    or (speaker is not None and (not isinstance(speaker, str) or not re.fullmatch(r"[0-9]{1,10}", speaker)))):
                raise ValueError("invalid segment")
    except (ValueError, UnicodeError) as exc:
        raise InferenceError(422, "invalid_alignment_segments", "待关联的发言区间无效。") from exc
    started = time.monotonic()
    try:
        tracks = diarizer.recording_activity(path, duration_ms)
    except SpeakerDiarizationError as exc:
        raise InferenceError(502, "speaker_diarization_failed", str(exc)) from exc
    return {
        "version": 1,
        "speaker_clustering": diarizer.recording_configuration,
        "processing_ms": round((time.monotonic() - started) * 1000),
        "labels": [row["speaker_local_id"] for row in attribute_transcript(segments, tracks, recover_fragments=True)],
    }


def review_overlap(diarizer, path):
    duration_ms = wav_duration(path, MAX_OVERLAP_REVIEW_SECONDS)
    try:
        tracks = diarizer.activity(path, duration_ms)
    except SpeakerDiarizationError as exc:
        raise InferenceError(503, OVERLAP_REVIEW_UNAVAILABLE, OVERLAP_REVIEW_NOTICE) from exc
    return {"version": 1, "intervals": simultaneous_intervals(tracks, MIN_OVERLAP_EVENT_MS)}


class Engine:
    def __init__(self):
        self.model = None
        self.qwen3_asr_model = None
        self.secondary_speaker_model = None
        self.diarizer = None
        self.quiet_diarizer = None
        self.overlap_detector = None
        self.speech_confirmation = None
        self.voice_cohort = None
        self.voice_cohort_size = 0
        self.voice_cohort_sha256 = None
        self.voice_nap_basis = None
        self.voice_cohort_languages = []
        self.as_norm_top_k = DEFAULT_AS_NORM_TOP_K
        self.state = "loading"
        self.busy = threading.Lock()
        self._waiting = threading.Lock()
        self.metrics = InferenceMetrics(INFERENCE_OPERATIONS.values())

    def acquire_model(self):
        # Keep one place for the next request. A fast series of short clips
        # cannot retake the model ahead of that waiter, and no WAV is buffered
        # by the handler until the model is available.
        if not self._waiting.acquire(blocking=False):
            return False
        try:
            return self.busy.acquire(timeout=MODEL_WAIT_SECONDS)
        finally:
            self._waiting.release()

    def voiceprint_ready(self):
        return self.overlap_detector is not None and (
            self.quiet_diarizer is None or self.quiet_diarizer.voice_ready()
        )

    def warm(self):
        started = time.monotonic()
        try:
            self.speech_confirmation = configured_speech_confirmation()
            self.diarizer, self.quiet_diarizer = configured_speaker_diarizers()
            self.model = load_model(merge_fragments=self.diarizer is None)
            self.qwen3_asr_model = load_qwen3_asr_model()
            self.secondary_speaker_model = load_secondary_speaker_model()
        except SpeechConfirmationError as exc:
            self.state = "unavailable"
            log("model_load_failed", "error", load_ms=round((time.monotonic() - started) * 1000),
                error_code="speech_confirmation_configuration", error_message=str(exc))
            return
        except SpeakerDiarizationError as exc:
            self.state = "unavailable"
            log("model_load_failed", "error", load_ms=round((time.monotonic() - started) * 1000),
                error_code="speaker_diarization_configuration", error_message=str(exc))
            return
        except ModelSnapshotMissing as exc:
            self.state = "unavailable"
            log("model_load_failed", "error", load_ms=round((time.monotonic() - started) * 1000),
                error_code="model_snapshot_missing", error_message=str(exc), component=exc.component)
            return
        except ModelSnapshotMismatch as exc:
            self.state = "unavailable"
            log("model_load_failed", "error", load_ms=round((time.monotonic() - started) * 1000),
                error_code="model_snapshot_mismatch", error_message=str(exc), component="spk_model")
            return
        except Exception as exc:
            self.state = "unavailable"
            log("model_load_failed", "error", load_ms=round((time.monotonic() - started) * 1000),
                error_code="model_unavailable", error_message="模型初始化失败。", error_type=type(exc).__name__)
            return
        try:
            self.overlap_detector = configured_overlap_detector()
        except Exception as exc:
            log("voice_overlap_load_failed", "error", error_code=OVERLAP_UNAVAILABLE,
                error_message=VOICE_OVERLAP_NOTICE, error_type=type(exc).__name__)
        else:
            if self.overlap_detector is None:
                log("voice_overlap_missing", "warning", error_code=OVERLAP_UNAVAILABLE, error_message=VOICE_OVERLAP_NOTICE)
        if self.quiet_diarizer is not None:
            try:
                self.quiet_diarizer.warm_voice()
            except SpeakerDiarizationError:
                # Keep transcription available. The next probe must retry this
                # same guard before it can produce a voiceprint.
                log("native_voice_load_failed", "error", error_code=OVERLAP_UNAVAILABLE,
                    error_message=VOICE_OVERLAP_NOTICE)
        try:
            model_id, revision = configured_speaker_identity()
            loaded_cohort, top_k = configured_voice_cohort(expected_model=model_id, expected_revision=revision)
        except ValueError as exc:
            self.state = "unavailable"
            log("model_load_failed", "error", load_ms=round((time.monotonic() - started) * 1000),
                error_code="voice_cohort_configuration", error_message=str(exc))
            return
        self.as_norm_top_k = top_k
        if loaded_cohort is not None:
            self.voice_cohort = loaded_cohort["matrix"]
            self.voice_cohort_size = loaded_cohort["count"]
            self.voice_cohort_sha256 = loaded_cohort["sha256"]
            self.voice_nap_basis = loaded_cohort.get("nap_basis")
            self.voice_cohort_languages = loaded_cohort.get("languages") or []
        self.state = "ok"
        configuration = None
        if self.diarizer is not None:
            configuration = (self.diarizer.recording_configuration if self.diarizer.mode == "recording"
                             else self.diarizer.configuration)
        log("models_ready", load_ms=round((time.monotonic() - started) * 1000),
            speaker_diarization=configuration,
            voice_overlap_detection=self.overlap_detector is not None,
            speech_confirmation=SPEECH_CONFIRMATION_REVISION if self.speech_confirmation else None,
            quiet_voice_guard=self.quiet_diarizer is not None, voiceprint_ready=self.voiceprint_ready(),
            as_norm_enabled=self.voice_cohort is not None, voice_cohort_size=self.voice_cohort_size)


def inference_token_from_environment():
    token = os.environ.get("RECORDER_INFERENCE_TOKEN", "").strip()
    path = os.environ.get("RECORDER_INFERENCE_TOKEN_FILE", "").strip()
    if path:
        if token:
            raise ValueError("configure either RECORDER_INFERENCE_TOKEN or RECORDER_INFERENCE_TOKEN_FILE")
        try:
            token = Path(path).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            raise ValueError("cannot read RECORDER_INFERENCE_TOKEN_FILE") from None
        if not token:
            raise ValueError("RECORDER_INFERENCE_TOKEN_FILE is empty")
    if "\r" in token or "\n" in token:
        raise ValueError("RECORDER_INFERENCE_TOKEN must not contain a line break")
    return token


def create_handler(engine, max_seconds=DEFAULT_MAX_SECONDS):
    token = inference_token_from_environment()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            pass

        def json_response(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
            return self.write_response(status, "application/json; charset=utf-8", body)

        def write_response(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            try:
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)
            except ConnectionError:
                self.close_connection = True
                return "inference_response_disconnected"
            except TimeoutError:
                self.close_connection = True
                return "inference_response_timeout"
            return None

        def do_GET(self):
            if self.path == "/healthz":
                if engine.state == "ok":
                    asr_id, _ = configured_asr_snapshot().identity
                    nap_rank = 0
                    if isinstance(engine.voice_nap_basis, tuple):
                        nap_rank = sum(int(b.shape[0]) for b in engine.voice_nap_basis if b is not None)
                    elif engine.voice_nap_basis is not None:
                        nap_rank = int(engine.voice_nap_basis.shape[0])
                    self.json_response(200, {
                        "status": "ok",
                        "voiceprint_ready": engine.voiceprint_ready(),
                        "as_norm_enabled": engine.voice_cohort is not None,
                        "voice_cohort_size": engine.voice_cohort_size,
                        "voice_nap_rank": nap_rank,
                        "voice_cohort_languages": engine.voice_cohort_languages,
                        "asr_model": asr_id,
                        "asr_language": configured_asr_language(),
                    })
                else:
                    self.reject_http(503, "model_unavailable", "模型尚未就绪。", status=engine.state)
            elif self.path == "/metrics":
                if not may_scrape(self.client_address[0], self.headers.get("Authorization", ""), METRICS_TOKEN):
                    self.reject_http(401, "metrics_auth", "没有读取推理指标的权限。")
                    return
                self.write_response(200, CONTENT_TYPE_LATEST, engine.metrics.render())
            else:
                self.reject_http(404, "not_found", "接口不存在。")

        def send_error(self, code, message=None, explain=None):
            # The HTTP parser can include raw request input in its explanation.
            self.close_connection = True
            if code == 501:
                self.reject_http(code, "http_method_unsupported", "推理服务不支持此 HTTP 方法。")
            else:
                self.reject_http(code, "http_request_invalid", "推理服务无法解析 HTTP 请求。")

        def reject_http(self, status_code, code, message, **details):
            self.json_response(status_code, {"code": code, "message": message, **details})
            headers = getattr(self, "headers", {})
            log("inference_http_rejected", "error" if status_code >= 500 else "info", status_code=status_code,
                error_code=code, error_message=message, **correlation_fields(headers))

        def do_POST(self):
            started = time.monotonic()
            identifiers = correlation_fields(self.headers)
            operation = INFERENCE_OPERATIONS.get(self.path)

            def finished(event, status, payload, **fields):
                delivery_error = self.json_response(status, payload)
                error_code = fields.get("error_code", "")
                duration_ms = round((time.monotonic() - started) * 1000)
                if operation is not None and error_code != "inference_auth":
                    outcome = "undelivered" if delivery_error else request_outcome(status, error_code)
                    engine.metrics.requests.labels(operation, outcome).inc()
                if delivery_error:
                    message = ("发送推理响应时连接已断开。" if delivery_error == "inference_response_disconnected"
                               else "发送推理响应超时。")
                    result_error = {"result_error_code": error_code} if error_code else {}
                    log("inference_response_undelivered", "warning", operation=operation or "unknown",
                        result_status_code=status, duration_ms=duration_ms, error_code=delivery_error,
                        error_message=message, **identifiers, **result_error)
                    return
                level = "error" if status >= 500 else "info"
                log(event, level, operation=operation or "unknown", status_code=status,
                    duration_ms=duration_ms, **identifiers, **fields)

            try:
                result = self.analyze(operation)
            except InvalidVoiceProbe as exc:
                finished("inference_rejected", 400, {"code": "invalid_voice_probe", "message": str(exc)},
                         error_code="invalid_voice_probe", error_message=str(exc))
            except SampleRejected as exc:
                configuration = voiceprint_configuration(engine.quiet_diarizer) if operation == "voiceprint" else {}
                if exc.tail_check_allowed:
                    configuration["tail_check_allowed"] = True
                finished("inference_rejected", 422, {"code": exc.code, "message": exc.message, **configuration},
                         error_code=exc.code, error_message=exc.message)
            except InferenceError as exc:
                payload = {"code": exc.code, "message": exc.message}
                if exc.receipt is not None:
                    payload["receipt"] = exc.receipt
                finished("inference_rejected", exc.status, payload,
                         error_code=exc.code, error_message=exc.message)
            except Exception as exc:
                message = "模型处理音频时失败，请重试。"
                finished("inference_failed", 500, {"code": "model_failed", "message": message},
                         error_code="model_failed", error_message=message,
                         error_type=type(exc).__name__)
            else:
                if operation == "transcribe":
                    finished("inference_finished", 200, result, processing_ms=result["processing_ms"], segments=len(result["segments"]),
                             speaker_clustering=result["parameters"]["speaker_clustering"])
                elif operation == "recording_speakers":
                    finished("recording_speakers_finished", 200, result, processing_ms=result["processing_ms"],
                             segments=len(result["labels"]), speaker_clustering=result["speaker_clustering"])
                elif operation == "overlap_review":
                    finished("overlap_review_finished", 200, result, intervals=len(result["intervals"]))
                elif operation == "voiceprint":
                    finished("voiceprint_finished", 200, result, low_level=result.get("low_level", False))
                elif operation == "voice_confirmation":
                    finished("voice_confirmation_finished", 200, result)
                else:
                    finished("voice_match_finished", 200, result, references=len(result["scores"]))

        def analyze(self, operation):
            if operation is None:
                raise InferenceError(404, "not_found", "接口不存在。")
            voiceprint = operation == "voiceprint"
            recording_speakers = operation == "recording_speakers"
            overlap_review = operation == "overlap_review"
            if token and not bearer_matches(self.headers.get("Authorization", ""), token):
                raise InferenceError(401, "inference_auth", "推理服务鉴权失败。")
            if operation == "voice_match":
                return self.match_vectors()
            if engine.state == "loading":
                raise InferenceError(503, "model_loading", "语音模型正在启动。")
            if engine.state != "ok":
                raise InferenceError(503, "model_unavailable", "模型尚未就绪，请检查推理服务后重试。")
            if voiceprint and engine.overlap_detector is None:
                raise InferenceError(503, OVERLAP_UNAVAILABLE, VOICE_OVERLAP_NOTICE)
            diarizer = engine.diarizer
            if overlap_review:
                diarizer = engine.quiet_diarizer or diarizer
                if diarizer is None:
                    raise InferenceError(503, OVERLAP_REVIEW_UNAVAILABLE, OVERLAP_REVIEW_NOTICE)
            if recording_speakers and (diarizer is None or diarizer.mode != "recording"
                    or self.headers.get("X-Speaker-Clustering") != diarizer.recording_configuration):
                raise InferenceError(409, "analysis_configuration_changed", "说话人分离配置已变更，请重试转录。")
            content_type = "application/octet-stream" if recording_speakers else "audio/wav"
            if self.headers.get_content_type() != content_type:
                raise InferenceError(415, "invalid_wav", "推理仅接收标准 WAV。")
            try:
                remaining = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                remaining = 0
            metadata_bytes = 0
            limit = MAX_SAMPLE_SECONDS if voiceprint else max_seconds
            if operation == "voice_confirmation":
                limit = 10
            if overlap_review:
                limit = MAX_OVERLAP_REVIEW_SECONDS
            if recording_speakers:
                try:
                    metadata_bytes = int(self.headers.get("X-Segment-Metadata-Bytes", "0"))
                except ValueError:
                    metadata_bytes = 0
                if not 0 < metadata_bytes <= MAX_ALIGNMENT_METADATA_BYTES:
                    raise InferenceError(413, "invalid_alignment_segments", "待关联的发言数据大小无效。")
                remaining -= metadata_bytes
                limit = min(limit, MAX_RECORDING_SECONDS)
            recording_ms = 0
            if operation == "transcribe":
                try:
                    recording_ms = int(self.headers.get("X-Recording-Duration-MS", "0"))
                except ValueError:
                    raise InferenceError(422, "invalid_duration", "录音时长无效。") from None
            if not 44 <= remaining <= BYTES_PER_SECOND * limit + 4096:
                raise InferenceError(413, "invalid_audio_size", "录音大小超出推理限制或文件为空。")
            if not engine.acquire_model():
                raise InferenceError(503, "model_busy", "模型正在处理其他录音，请稍后重试。")
            try:
                self.connection.settimeout(60)
                metadata = self.rfile.read(metadata_bytes) if metadata_bytes else None
                with tempfile.NamedTemporaryFile(suffix=".wav") as temp:
                    while remaining:
                        block = self.rfile.read(min(remaining, 64 * 1024))
                        if not block:
                            raise InferenceError(400, "incomplete_upload", "推理服务没有收到完整音频。")
                        temp.write(block)
                        remaining -= len(block)
                    temp.flush()
                    with engine.metrics.processing.labels(operation).time():
                        if operation == "voice_confirmation":
                            return review_confirmation(engine.quiet_diarizer, temp.name, self.headers)
                        if voiceprint:
                            wav_duration(temp.name, max_seconds)
                            try:
                                return extract_voiceprint(
                                    engine.model, temp.name, engine.overlap_detector,
                                    voice_probe(self.headers), engine.quiet_diarizer,
                                    check_parent=self.headers.get("X-Voice-Check-Parent") == "1",
                                    secondary_speaker_model=engine.secondary_speaker_model)
                            except SpeakerDiarizationError as exc:
                                raise InferenceError(503, OVERLAP_UNAVAILABLE, VOICE_OVERLAP_NOTICE) from exc
                        if recording_speakers:
                            return align_recording(diarizer, temp.name, metadata, max_seconds)
                        if overlap_review:
                            return review_overlap(diarizer, temp.name)
                        return transcribe(engine.model, temp.name, diarizer, max_seconds, recording_ms,
                                          speech_confirmation=engine.speech_confirmation,
                                          qwen3_asr_model=engine.qwen3_asr_model)
            finally:
                engine.busy.release()

        def match_vectors(self):
            if self.headers.get_content_type() != "application/json":
                raise InferenceError(415, "invalid_voice_match_type", "比对请求需要 JSON。")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if not 0 < length <= 1024 * 1024:
                raise InferenceError(413, "voice_match_request_size", "声纹比对请求大小无效。")
            self.connection.settimeout(15)
            try:
                payload = json.loads(self.rfile.read(length))
                with engine.metrics.processing.labels("voice_match").time():
                    return cosine_scores(
                        payload,
                        cohort=engine.voice_cohort,
                        as_norm_top_k=engine.as_norm_top_k,
                        nap_basis=engine.voice_nap_basis,
                    )
            except (ValueError, UnicodeError, OverflowError) as exc:
                raise InferenceError(422, "invalid_voice_vectors", "待比对的声纹格式无效。") from exc

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("serve", "prepare", "inspect"), nargs="?", default="serve")
    parser.add_argument("audio", nargs="?", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "inspect":
        if args.audio is None:
            parser.error("inspect requires a standard WAV file")
        wav_duration(args.audio, configured_max_audio_seconds())
        result = load_model().generate(input=str(args.audio), **OPTIONS)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=lambda value: value.tolist()))
    else:
        configure_service_logging()
        try:
            configured_speaker_snapshot()
        except ValueError as exc:
            log("inference_configuration_invalid", "error", error_code="speaker_model_configuration", error_message=str(exc))
            raise SystemExit(1) from None
        try:
            max_seconds = configured_max_audio_seconds()
        except ValueError:
            log("inference_configuration_invalid", "error", error_code="inference_audio_limit_invalid",
                error_message="RECORDER_MAX_AUDIO_SECONDS 必须是正整数。")
            raise SystemExit(1) from None
        engine = Engine()
        try:
            handler = create_handler(engine, max_seconds)
        except ValueError as exc:
            log("inference_configuration_invalid", "error", error_code="inference_token_configuration",
                error_message=str(exc))
            raise SystemExit(1) from None
        address = os.environ.get("RECORDER_INFERENCE_ADDR", "127.0.0.1")
        try:
            port = int(os.environ.get("RECORDER_INFERENCE_PORT", "8000"))
            server = InferenceHTTPServer((address, port), handler)
        except (ValueError, OSError, OverflowError) as exc:
            log("inference_listener_failed", "error", error_code="inference_listener_unavailable",
                error_message="推理服务监听失败，请检查监听地址和端口。", error_type=type(exc).__name__)
            raise SystemExit(1) from None

        def stop(_number, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
        with server:
            threading.Thread(target=engine.warm, daemon=True).start()
            log("inference_listening", address=address, port=port)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                if engine.quiet_diarizer is not None:
                    engine.quiet_diarizer.close()


if __name__ == "__main__":
    main()
