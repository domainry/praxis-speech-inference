import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from speaker_tracks import parse_activity


# Recorder's five-minute windows can extend by the quiet-cut search interval
# and overlap at both ends. Full-attention diarization is bounded to that input.
MAX_WINDOW_MS = 330_000
MAX_RECORDING_SECONDS = 3600
MAX_TRACK_RESPONSE = 2 << 20
TRACK_TIMEOUT_SECONDS = 120
RECORDING_TIMEOUT_SECONDS = 15 * 60
# Each model pass has a separate timeout within the gateway's 45 s deadline.
QUIET_VOICE_STARTUP_SECONDS = 15
QUIET_VOICE_TIMEOUT_SECONDS = 8
VOICE_WORKER_PATH = Path(__file__).with_name("native_voice_worker.py")


class SpeakerDiarizationError(RuntimeError):
    pass


def _file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class ResidentVoiceWorker:
    def __init__(self, library, weights):
        self.library, self.weights = library, weights
        self.lock = threading.Lock()
        self.closed = False
        self._ready = False
        self.process = self.connection = self.responses = None

    def ready(self):
        # Health checks must not queue behind model loading or a running probe.
        process = self.process
        return self._ready and process is not None and process.poll() is None

    def warm(self):
        with self.lock:
            self._ensure_ready()

    def _ensure_ready(self):
        if self.closed:
            raise SpeakerDiarizationError("声纹质检已经停止。")
        if self.ready():
            return
        self._stop()
        try:
            self._start()
        except (OSError, ValueError) as exc:
            self._stop()
            raise SpeakerDiarizationError("声纹质检模型启动失败，请稍后重试。") from exc

    def _start(self):
        self.connection, child = socket.socketpair()
        with child:
            self.responses = self.connection.makefile("rb")
            self.process = subprocess.Popen(
                [sys.executable, str(VOICE_WORKER_PATH), str(child.fileno()), str(self.library), str(self.weights)],
                pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={"PATH": os.defpath},
            )
        self.connection.settimeout(QUIET_VOICE_STARTUP_SECONDS)
        if self.responses.readline(6) != b"ready\n":
            raise ValueError("invalid voice worker startup response")
        self._ready = True

    def _stop(self):
        self._ready = False
        if self.responses is not None:
            self.responses.close()
            self.responses = None
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            try:
                self.process.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None

    def close(self):
        with self.lock:
            self.closed = True
            self._stop()

    def activity(self, audio, duration_ms):
        return self._request(os.fsdecode(audio), lambda result: parse_activity(result, duration_ms))

    def confirmation_conflict(self, audio, split):
        def parse(result):
            if type(result) is not bool:
                raise ValueError("invalid confirmation result")
            return result

        return self._request({"audio": os.fsdecode(audio), "confirmation_samples": split}, parse)

    def voice_probe_scores(self, audio, start, end):
        def parse(result):
            if (not isinstance(result, list) or len(result) != 3 or
                    any(type(value) not in (int, float) or not 0 <= value <= 1 for value in result)):
                raise ValueError("invalid voice probe scores")
            return tuple(result)

        return self._request({"audio": os.fsdecode(audio), "start": start, "end": end}, parse)

    def _request(self, request, parse):
        with self.lock:
            self._ensure_ready()
            try:
                self.connection.settimeout(QUIET_VOICE_TIMEOUT_SECONDS)
                self.connection.sendall(json.dumps(request).encode() + b"\n")
                payload = self.responses.readline(MAX_TRACK_RESPONSE + 1)
                if len(payload) > MAX_TRACK_RESPONSE or not payload.endswith(b"\n"):
                    raise ValueError("invalid speaker tracks response")
                return parse(json.loads(payload))
            except (OSError, ValueError, OverflowError) as exc:
                self._stop()
                raise SpeakerDiarizationError("声纹质检模型暂不可用，请稍后重试。") from exc


class NativeSpeakerDiarizer:
    def __init__(self, executable, weights, mode="window"):
        self.mode = mode
        try:
            self.executable = Path(executable).resolve(strict=True)
            self.weights = Path(weights).resolve(strict=True)
            if not self.executable.is_file() or not os.access(self.executable, os.X_OK) or not self.weights.is_file():
                raise OSError("invalid diarization inputs")
            self.files = (self.executable, self.weights)
            self.voice_worker = None
            if mode == "quiet_voice":
                extension = "dylib" if sys.platform == "darwin" else "so"
                library = (self.executable.parent.parent / "lib" / f"libnemo_speech_asr_c.{extension}").resolve(strict=True)
                self.files = (*self.files, library)
                self.voice_worker = ResidentVoiceWorker(library, self.weights)
            self.identity = tuple(_file_identity(path) for path in self.files)
            version = hashlib.sha256()
            for path in self.files:
                with path.open("rb") as file:
                    version.update(hashlib.file_digest(file, "sha256").digest())
            digest = version.hexdigest()[:24]
            self.configuration = "funasr-nemotron-v3-single-track-v1-" + digest
            self.short_turn_configuration = "funasr-nemotron-v3-short-turns-v3-" + digest
            self.recording_configuration = "funasr-nemotron-v3-recording-v5-" + digest
            self._check_identity()
        except (OSError, ValueError) as exc:
            raise SpeakerDiarizationError("无法读取已配置的说话人分离程序或模型。") from exc

    def _check_identity(self):
        if tuple(_file_identity(path) for path in self.files) != self.identity:
            raise SpeakerDiarizationError("说话人分离程序或模型已更新，请重启推理服务。")

    def warm_voice(self):
        if self.voice_worker is None:
            raise SpeakerDiarizationError("未配置独立声纹质检。")
        self._check_voice_identity()
        self.voice_worker.warm()
        self._check_voice_identity()

    def voice_ready(self):
        if self.voice_worker is None or not self.voice_worker.ready():
            return False
        try:
            self._check_identity()
        except (OSError, SpeakerDiarizationError):
            return False
        return True

    def activity(self, audio, duration_ms):
        if duration_ms > MAX_WINDOW_MS:
            raise SpeakerDiarizationError("录音超过独立说话人轨道的单窗口时长。")
        if self.voice_worker is None:
            return self._activity(audio, duration_ms, "v3-offline", TRACK_TIMEOUT_SECONDS)
        self._check_voice_identity()
        tracks = self.voice_worker.activity(audio, duration_ms)
        self._check_voice_identity()
        return tracks

    def voice_probe_scores(self, audio, start, end):
        if self.voice_worker is None:
            raise SpeakerDiarizationError("未配置独立声纹质检。")
        self._check_voice_identity()
        scores = self.voice_worker.voice_probe_scores(audio, start, end)
        self._check_voice_identity()
        return scores

    def confirmation_conflict(self, audio, split):
        if self.voice_worker is None:
            raise SpeakerDiarizationError("未配置独立声纹质检。")
        self._check_voice_identity()
        conflict = self.voice_worker.confirmation_conflict(audio, split)
        self._check_voice_identity()
        return conflict

    def _check_voice_identity(self):
        try:
            self._check_identity()
        except OSError as exc:
            self.voice_worker.close()
            raise SpeakerDiarizationError("无法读取声纹质检模型，请检查推理配置。") from exc
        except SpeakerDiarizationError:
            self.voice_worker.close()
            raise

    def close(self):
        if self.voice_worker is not None:
            self.voice_worker.close()

    def use_recording(self, duration_ms, max_seconds):
        return self.mode == "recording" and 0 < duration_ms <= min(max_seconds, MAX_RECORDING_SECONDS) * 1000

    def recording_activity(self, audio, duration_ms):
        if not self.use_recording(duration_ms, MAX_RECORDING_SECONDS):
            raise SpeakerDiarizationError("录音超过整场说话人分离时长上限。")
        tracks = self._activity(audio, duration_ms, "v3-streaming", RECORDING_TIMEOUT_SECONDS)
        if not tracks:
            raise SpeakerDiarizationError("整场说话人分离没有返回语音轨道。")
        return tracks

    def _activity(self, audio, duration_ms, preset, timeout):
        try:
            self._check_identity()
            with tempfile.TemporaryDirectory(prefix="recorder-speaker-") as directory:
                output = Path(directory) / "tracks.json"
                subprocess.run(
                    [str(self.executable), "diarize", str(audio), "--model", str(self.weights), "--device", "cpu",
                     "--preset", preset, "--format", "json", "--output", str(output)],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    env={"PATH": os.defpath}, check=True, timeout=timeout,
                )
                self._check_identity()
                with output.open("rb") as file:
                    payload = file.read(MAX_TRACK_RESPONSE + 1)
                if len(payload) > MAX_TRACK_RESPONSE:
                    raise ValueError("speaker tracks response exceeded limit")
                return parse_activity(json.loads(payload), duration_ms)
        except subprocess.TimeoutExpired as exc:
            raise SpeakerDiarizationError("独立说话人分离超时，可继续转录重试。") from exc
        except (OSError, subprocess.CalledProcessError, ValueError, OverflowError) as exc:
            raise SpeakerDiarizationError("无法生成有效的说话人轨道，可继续转录重试。") from exc


def configured_speaker_diarizers():
    executable = os.environ.get("RECORDER_DIARIZATION_BINARY", "").strip()
    weights = os.environ.get("RECORDER_DIARIZATION_MODEL_FILE", "").strip()
    mode = os.environ.get("RECORDER_DIARIZATION_MODE", "").strip() or "window"
    voice_guard = os.environ.get("RECORDER_VOICE_NATIVE_GUARD", "").strip().lower()
    if mode not in ("window", "recording", "quiet_voice"):
        raise SpeakerDiarizationError("说话人分离模式须为 window、recording 或 quiet_voice。")
    if voice_guard not in ("", "true", "false"):
        raise SpeakerDiarizationError("原生声纹复核开关须为 true 或 false。")
    needs_guard = mode == "quiet_voice" or voice_guard == "true"
    if not executable and not weights and mode == "window" and not needs_guard:
        return None, None
    if not executable or not weights:
        raise SpeakerDiarizationError("请同时配置说话人分离程序和模型文件。")
    transcription = NativeSpeakerDiarizer(executable, weights, mode) if mode != "quiet_voice" else None
    guard = NativeSpeakerDiarizer(executable, weights, "quiet_voice") if needs_guard else None
    return transcription, guard
