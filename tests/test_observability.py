import contextlib
import io
import json
import os
import socket
import unittest
import wave
from http.client import HTTPResponse
from pathlib import Path
from unittest.mock import Mock, patch

import server
import tracing


class ObservabilityEnhancementTest(unittest.TestCase):
    def test_safe_error_frames_exposes_locations_without_exception_message(self):
        try:
            raise RuntimeError("secret-file-path-or-audio-snippet")
        except RuntimeError as exc:
            frames = server.safe_error_frames(exc)
        self.assertTrue(frames)
        joined = "\n".join(frames)
        self.assertIn("test_observability.py:", joined)
        self.assertNotIn("secret-file-path", joined)
        self.assertNotIn("/", joined)

    def test_readiness_gauges_and_audio_seconds_metrics_are_tracked(self):
        engine = server.Engine()
        self.assertEqual(engine.metrics.registry.get_sample_value("recorder_inference_ready"), 0)
        self.assertEqual(engine.metrics.registry.get_sample_value("recorder_inference_voiceprint_ready"), 0)

        engine.state = "ok"
        engine.overlap_detector = object()
        engine.metrics.set_readiness(ready=True, voiceprint_ready=engine.voiceprint_ready())
        self.assertEqual(engine.metrics.registry.get_sample_value("recorder_inference_ready"), 1)
        self.assertEqual(engine.metrics.registry.get_sample_value("recorder_inference_voiceprint_ready"), 1)

        model = Mock()
        model.generate.return_value = [{"sentence_info": [{"start": 0, "end": 1000, "text": "你好。", "spk": 0}]}]
        timings = {}
        with patch.object(server, "wav_duration", return_value=2500), patch.object(server, "aliyun_asr_enabled", return_value=False):
            server.transcribe(model, Path("sample.wav"), metrics=engine.metrics, stage_timings=timings)
        self.assertAlmostEqual(
            engine.metrics.registry.get_sample_value("recorder_inference_audio_seconds_total", {"operation": "transcribe"}),
            2.5,
        )
        self.assertEqual(engine.metrics.registry.get_sample_value("recorder_inference_asr_provider_requests_total", {"provider": "funasr", "outcome": "succeeded"}), 1)
        self.assertEqual(timings["audio_ms"], 2500)
        self.assertIn("asr_ms", timings)
        self.assertIn("diarization_ms", timings)

    def test_aliyun_fallback_increments_metric_and_logs_correlation_ids(self):
        engine = server.Engine()
        model = Mock()
        model.generate.return_value = [{"sentence_info": [{"start": 0, "end": 1000, "text": "本地兜底。", "spk": 0}]}]
        buf = io.StringIO()
        with (
            patch.object(server, "wav_duration", return_value=1000),
            patch.object(server, "aliyun_asr_enabled", return_value=True),
            patch.object(server, "transcribe_wav_aliyun", side_effect=server.AliyunASRError("private-api-key-error")),
            contextlib.redirect_stdout(buf),
        ):
            server.transcribe(
                model,
                Path("sample.wav"),
                metrics=engine.metrics,
                identifiers={"trace_id": "a" * 32, "inference_call_id": "D" * 26},
            )
        entry = json.loads(buf.getvalue())
        self.assertEqual(entry["event"], "aliyun_asr_fallback_to_local")
        self.assertEqual(entry["trace_id"], "a" * 32)
        self.assertEqual(entry["error_type"], "AliyunASRError")
        self.assertNotIn("private-api-key", buf.getvalue())
        self.assertEqual(
            engine.metrics.registry.get_sample_value("recorder_inference_asr_fallback_total", {"from_provider": "aliyun", "to_provider": "local"}),
            1,
        )

    def test_transcribe_logs_started_and_finished_and_resets_in_flight(self):
        engine = server.Engine()
        engine.state = "ok"
        engine.model = Mock()
        engine.model.generate.return_value = [{"sentence_info": [{"start": 0, "end": 100, "text": "测试。", "spk": 0}]}]
        audio = io.BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0" * 3200)
        headers = (
            f"POST /v1/transcribe HTTP/1.1\r\nHost: localhost\r\n"
            f"Content-Type: audio/wav\r\nContent-Length: {len(audio.getvalue())}\r\n"
            f"X-Inference-Call-ID: {'D' * 26}\r\nConnection: close\r\n\r\n"
        ).encode()
        buf = io.StringIO()
        env = {"RECORDER_INFERENCE_TOKEN": "", "RECORDER_INFERENCE_TOKEN_FILE": ""}
        with patch.dict(os.environ, env), patch.object(server, "aliyun_asr_enabled", return_value=False), contextlib.redirect_stdout(buf):
            handler = server.create_handler(engine)
            incoming, outgoing = socket.socketpair()
            with incoming, outgoing:
                outgoing.sendall(headers + audio.getvalue())
                handler(incoming, ("127.0.0.1", 0), None)
                response = HTTPResponse(outgoing)
                response.begin()
                self.assertEqual(response.status, 200)
        lines = [json.loads(line) for line in buf.getvalue().splitlines()]
        self.assertEqual([line["event"] for line in lines], ["inference_started", "inference_finished"])
        self.assertEqual(lines[0]["inference_call_id"], "D" * 26)
        self.assertIn("asr_ms", lines[1])
        self.assertEqual(engine.metrics.registry.get_sample_value("recorder_inference_in_flight"), 0)

    def test_tracing_helpers_are_noop_without_otlp_endpoint(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(tracing.init_tracing())
        with tracing.start_server_span("inference.transcribe", {}) as span:
            self.assertIsNone(span)
        with tracing.start_stage_span("inference.asr") as child:
            self.assertIsNone(child)


if __name__ == "__main__":
    unittest.main()
