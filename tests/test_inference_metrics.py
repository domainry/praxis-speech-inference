import json
import os
import threading
import unittest
from http.client import HTTPConnection
from http.server import HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from prometheus_client.parser import text_string_to_metric_families

import server
from inference_metrics import may_scrape


class InferenceMetricsTest(unittest.TestCase):
    def test_only_one_request_can_wait_for_the_model_and_new_requests_cannot_jump_ahead(self):
        engine = server.Engine()
        busy = engine.busy
        waiting = threading.Event()
        acquired = []

        def wait_for_model(*, timeout):
            waiting.set()
            return busy.acquire(timeout=timeout)

        with busy, patch.object(engine, "busy", acquire=wait_for_model):
            worker = threading.Thread(target=lambda: acquired.append(engine.acquire_model()))
            worker.start()
            self.assertTrue(waiting.wait(2))
            self.assertFalse(engine.acquire_model())
        worker.join(2)
        self.assertEqual(acquired, [True])
        self.assertTrue(busy.locked())
        busy.release()
        self.assertTrue(engine.acquire_model())
        busy.release()

    def test_timed_out_request_releases_the_waiting_slot(self):
        engine = server.Engine()
        with engine.busy, patch.object(server, "MODEL_WAIT_SECONDS", 0):
            self.assertFalse(engine.acquire_model())
        self.assertTrue(engine.acquire_model())
        engine.busy.release()

    def request(self, httpd, method, path, body=None, headers=None):
        connection = HTTPConnection(*httpd.server_address, timeout=3)
        try:
            connection.request(method, path, body, headers or {})
            response = connection.getresponse()
            return response.status, response.getheader("Content-Type"), response.read()
        finally:
            connection.close()

    def test_metrics_requires_its_own_token_and_tracks_known_requests(self):
        engine = server.Engine()
        engine.state = "ok"
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, {"RECORDER_INFERENCE_TOKEN": "", "RECORDER_INFERENCE_TOKEN_FILE": directory + "/token"}),
            patch.object(server, "METRICS_TOKEN", "test-monitor"),
        ):
            Path(directory, "token").write_text("test-model\n", encoding="utf-8")
            with HTTPServer(("127.0.0.1", 0), server.create_handler(engine)) as httpd:
                worker = threading.Thread(target=httpd.serve_forever)
                worker.start()
                try:
                    self.assertEqual(self.request(httpd, "GET", "/metrics")[0], 401)
                    model = {"Authorization": "Bearer test-model"}
                    metrics = {"Authorization": "Bearer test-monitor"}
                    self.assertEqual(self.request(httpd, "GET", "/metrics", headers=model)[0], 401)
                    vector = [1] + [0] * 191
                    match = json.dumps({"version": 1, "probe": vector, "references": [vector]})
                    match_headers = {**model, "Content-Type": "application/json", "X-Job-ID": "a" * 32}
                    self.assertEqual(self.request(httpd, "POST", "/v1/voice-match", match)[0], 401)
                    self.assertEqual(self.request(httpd, "POST", "/v1/voice-match", match, match_headers)[0], 200)
                    self.assertEqual(self.request(httpd, "POST", "/v1/voice-match", match, metrics)[0], 401)
                    self.assertEqual(self.request(httpd, "POST", "/v1/voice-match", "{}", match_headers)[0], 422)
                    self.assertEqual(self.request(httpd, "POST", "/v1/unregistered", "{}", match_headers)[0], 404)
                    audio_headers = {**model, "Content-Type": "audio/wav"}
                    with engine.busy:
                        self.assertEqual(self.request(httpd, "POST", "/v1/transcribe", bytes(64), audio_headers)[0], 503)
                    with patch.object(server, "transcribe", side_effect=server.InferenceError(422, "no_speech", "测试")):
                        self.assertEqual(self.request(httpd, "POST", "/v1/transcribe", bytes(64), audio_headers)[0], 422)
                    status, content_type, payload = self.request(httpd, "GET", "/metrics", headers=metrics)
                finally:
                    httpd.shutdown()
                    worker.join()

        self.assertEqual(status, 200)
        self.assertTrue(content_type.startswith("text/plain"))
        samples = [sample for family in text_string_to_metric_families(payload.decode()) for sample in family.samples]

        def value(name, **labels):
            return next(sample.value for sample in samples if sample.name == name and sample.labels == labels)

        self.assertEqual(value("recorder_inference_requests_total", operation="voice_match", outcome="succeeded"), 1)
        self.assertEqual(value("recorder_inference_requests_total", operation="voice_match", outcome="rejected"), 1)
        self.assertEqual(value("recorder_inference_requests_total", operation="transcribe", outcome="busy"), 1)
        self.assertEqual(value("recorder_inference_requests_total", operation="transcribe", outcome="no_result"), 1)
        self.assertEqual(value("recorder_inference_processing_duration_seconds_count", operation="transcribe"), 1)
        self.assertEqual(value("recorder_inference_processing_duration_seconds_count", operation="voice_match"), 2)
        for secret in (b"test-model", b"test-monitor", b"a" * 32, b"unregistered"):
            self.assertNotIn(secret, payload)

    def test_no_token_limits_default_scraping_to_the_local_peer(self):
        self.assertTrue(may_scrape("127.0.0.1", "", ""))
        self.assertTrue(may_scrape("::1", "", ""))
        self.assertFalse(may_scrape("192.0.2.10", "", ""))
        self.assertFalse(may_scrape("192.0.2.10", "Bearer miss", "monitor"))

    def test_voice_quality_rejection_carries_its_configuration(self):
        engine = server.Engine()
        engine.state = "ok"
        engine.overlap_detector = object()
        with (
            patch.dict(os.environ, {"RECORDER_INFERENCE_TOKEN": "test-model", "RECORDER_INFERENCE_TOKEN_FILE": ""}),
            patch.object(server, "wav_duration", return_value=3000),
            patch.object(server, "extract_voiceprint", side_effect=server.SampleRejected("voice_sample_overlap", "样本重叠")),
            HTTPServer(("127.0.0.1", 0), server.create_handler(engine)) as httpd,
        ):
            worker = threading.Thread(target=httpd.serve_forever)
            worker.start()
            try:
                status, _, payload = self.request(httpd, "POST", "/v1/voiceprint", bytes(64),
                                                  {"Authorization": "Bearer test-model", "Content-Type": "audio/wav"})
            finally:
                httpd.shutdown()
                worker.join()
        self.assertEqual(status, 422)
        self.assertEqual(json.loads(payload), {"code": "voice_sample_overlap", "message": "样本重叠",
                                               **server.voiceprint_configuration()})
        self.assertTrue(may_scrape("192.0.2.10", "Bearer monitor", "monitor"))

    def test_native_voice_detector_failure_reports_unavailable_without_model_details(self):
        engine = server.Engine()
        engine.state = "ok"
        engine.overlap_detector = object()
        with (
            patch.dict(os.environ, {"RECORDER_INFERENCE_TOKEN": "test-model", "RECORDER_INFERENCE_TOKEN_FILE": ""}),
            patch.object(server, "wav_duration", return_value=3000),
            patch.object(server, "extract_voiceprint", side_effect=server.SpeakerDiarizationError("private detector path")),
            HTTPServer(("127.0.0.1", 0), server.create_handler(engine)) as httpd,
        ):
            worker = threading.Thread(target=httpd.serve_forever)
            worker.start()
            try:
                status, _, payload = self.request(httpd, "POST", "/v1/voiceprint", bytes(64),
                                                  {"Authorization": "Bearer test-model", "Content-Type": "audio/wav"})
            finally:
                httpd.shutdown()
                worker.join()
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(payload), {"code": server.OVERLAP_UNAVAILABLE, "message": server.VOICE_OVERLAP_NOTICE})
        self.assertIn(b'operation="voiceprint",outcome="unavailable"} 1.0', engine.metrics.render())

    def test_failed_native_warmup_keeps_transcription_and_requires_the_guard_for_recovery(self):
        guard = Mock()
        guard.warm_voice.side_effect = server.SpeakerDiarizationError("private model path")
        guard.voice_ready.return_value = False
        guard.activity.side_effect = server.SpeakerDiarizationError("private model path")

        def extract(_model, path, _detector, _probe, current_guard, *, check_parent, **_kwargs):
            self.assertFalse(check_parent)
            self.assertIs(current_guard, guard)
            current_guard.activity(path, 3000)
            guard.voice_ready.return_value = True
            return {"version": 1}

        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(server, "configured_speech_confirmation"),
            patch.object(server, "load_model"),
            patch.object(server, "load_qwen3_asr_model", return_value=None),
            patch.object(server, "load_secondary_speaker_model", return_value=None),
            patch.object(server, "configured_speaker_diarizers", return_value=(None, guard)),
            patch.object(server, "configured_overlap_detector"),
            patch.object(server, "log") as log,
            patch.object(server, "wav_duration", return_value=3000),
            patch.object(server, "extract_voiceprint", side_effect=extract),
            patch.object(server, "transcribe", return_value={"processing_ms": 1, "segments": [],
                                                             "parameters": {"speaker_clustering": "fixture"}}),
        ):
            engine = server.Engine()
            engine.warm()
            guard.warm_voice.assert_called_once_with()
            with HTTPServer(("127.0.0.1", 0), server.create_handler(engine)) as httpd:
                worker = threading.Thread(target=httpd.serve_forever)
                worker.start()
                try:
                    headers = {"Content-Type": "audio/wav"}
                    status, _, health = self.request(httpd, "GET", "/healthz")
                    health_payload = json.loads(health)
                    self.assertEqual((status, health_payload.get("status"), health_payload.get("voiceprint_ready")), (200, "ok", False))
                    self.assertEqual(self.request(httpd, "POST", "/v1/transcribe", bytes(64), headers)[0], 200)
                    status, _, response = self.request(httpd, "POST", "/v1/voiceprint", bytes(64), headers)
                    self.assertEqual((status, json.loads(response)["code"]), (503, server.OVERLAP_UNAVAILABLE))
                    guard.activity.side_effect = None
                    self.assertEqual(self.request(httpd, "POST", "/v1/voiceprint", bytes(64), headers)[0], 200)
                    self.assertTrue(json.loads(self.request(httpd, "GET", "/healthz")[2])["voiceprint_ready"])
                finally:
                    httpd.shutdown()
                    worker.join()
            self.assertNotIn("private model path", str(log.call_args_list))

    def test_missing_or_invalid_voice_guard_blocks_voiceprints_and_keeps_transcription_available(self):
        for unavailable in (None, ValueError("private model filename")):
            with (
                self.subTest(invalid=unavailable is not None),
                patch.dict(os.environ, {"RECORDER_INFERENCE_TOKEN": "test-model", "RECORDER_INFERENCE_TOKEN_FILE": ""}),
                patch.object(server, "load_model"),
            patch.object(server, "load_qwen3_asr_model", return_value=None),
            patch.object(server, "load_secondary_speaker_model", return_value=None),
                patch.object(server, "configured_speaker_diarizers", return_value=(None, None)),
                patch.object(server, "configured_overlap_detector", return_value=None, side_effect=unavailable),
                patch.object(server, "log") as log,
                patch.object(server, "extract_voiceprint") as extract,
                patch.object(server, "transcribe", return_value={"processing_ms": 1, "segments": [],
                                                                 "parameters": {"speaker_clustering": "fixture"}}),
            ):
                engine = server.Engine()
                engine.warm()
                with HTTPServer(("127.0.0.1", 0), server.create_handler(engine)) as httpd:
                    worker = threading.Thread(target=httpd.serve_forever)
                    worker.start()
                    try:
                        status, _, health = self.request(httpd, "GET", "/healthz")
                        health_payload = json.loads(health)
                        self.assertEqual((status, health_payload.get("status"), health_payload.get("voiceprint_ready")), (200, "ok", False))
                        headers = {"Authorization": "Bearer test-model", "Content-Type": "audio/wav"}
                        self.assertEqual(self.request(httpd, "POST", "/v1/transcribe", bytes(64), headers)[0], 200)
                        status, _, response = self.request(httpd, "POST", "/v1/voiceprint", bytes(64), headers)
                        self.assertEqual(status, 503)
                        self.assertEqual(json.loads(response)["code"], server.OVERLAP_UNAVAILABLE)
                    finally:
                        httpd.shutdown()
                        worker.join()
                self.assertIn(b'operation="voiceprint",outcome="unavailable"} 1.0', engine.metrics.render())
                extract.assert_not_called()
                self.assertNotIn("private model filename", str(log.call_args_list))
