import contextlib
from http.client import HTTPResponse
import io
import json
import os
import socket
import subprocess
import sys
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import server
from server import correlation_fields
from speech_confirmation import SpeechActivity, SpeechConfirmation


class InferenceCorrelationTest(unittest.TestCase):
    def test_speech_confirmation_filters_only_sentences_without_acoustic_support(self):
        model = Mock()
        model.generate.return_value = [{"sentence_info": [
            {"start": 10, "end": 100, "text": "嗯。", "spk": 0},
            {"start": 500, "end": 800, "text": "好。", "spk": 1},
        ]}]
        confirmation = SpeechConfirmation.__new__(SpeechConfirmation)
        confirmation.activity = Mock(return_value=SpeechActivity(np.array([480]), np.array([])))
        with patch.object(server, "wav_duration", return_value=1000):
            original = server.transcribe(model, Path("recording.wav"))
            filtered = server.transcribe(model, Path("recording.wav"), speech_confirmation=confirmation)
            self.assertEqual(filtered["segments"], original["segments"][1:])
            original_vad = original["parameters"]["components"]["vad_model"]
            self.assertEqual(filtered["parameters"]["components"]["vad_model"],
                             (original_vad[0], f"{original_vad[1]}+silero-v6.3-confirm-v2"))
            confirmation.activity.return_value = SpeechActivity(np.array([]), np.array([]))
            with self.assertRaises(server.InferenceError) as failure:
                server.transcribe(model, Path("recording.wav"), speech_confirmation=confirmation)
            self.assertEqual((failure.exception.status, failure.exception.code), (422, "no_speech"))
            receipt = failure.exception.receipt
            self.assertEqual(receipt["parameters"], filtered["parameters"])
            self.assertEqual(receipt["segments"], [])

    def test_transcribe_http_silence_includes_the_window_profile(self):
        engine = server.Engine()
        engine.state = "ok"
        engine.model = Mock()
        engine.model.generate.return_value = []
        audio = io.BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0" * 3200)
        headers = (f"POST /v1/transcribe HTTP/1.1\r\nHost: localhost\r\n"
                   f"Content-Type: audio/wav\r\nContent-Length: {len(audio.getvalue())}\r\n"
                   "Connection: close\r\n\r\n").encode()
        environment = {"RECORDER_INFERENCE_TOKEN": "", "RECORDER_INFERENCE_TOKEN_FILE": ""}
        with patch.dict(os.environ, environment), contextlib.redirect_stdout(io.StringIO()):
            handler = server.create_handler(engine)
            incoming, outgoing = socket.socketpair()
            with incoming, outgoing:
                outgoing.sendall(headers + audio.getvalue())
                handler(incoming, ("127.0.0.1", 0), None)
                response = HTTPResponse(outgoing)
                response.begin()
                self.assertEqual(response.status, 422)
                result = json.load(response)
        self.assertEqual(result["code"], "no_speech")
        receipt = result["receipt"]
        self.assertEqual(receipt["segments"], [])
        self.assertEqual(receipt["parameters"]["components"]["vad_model"], list(server.model_components()["vad_model"]))

    def test_empty_decoder_output_is_no_speech(self):
        for result, expected in (
            ([], (422, "no_speech")),
            ([{"text": "", "timestamp": []}], (422, "no_speech")),
            (None, (502, "invalid_model_result")),
            ([None], (502, "invalid_model_result")),
            ([{}, {}], (502, "invalid_model_result")),
            ([{"text": "你好"}], (502, "missing_timestamps")),
        ):
            with self.subTest(result=result), self.assertRaises(server.InferenceError) as raised:
                server.normalize(result, 5000)
            self.assertEqual((raised.exception.status, raised.exception.code), expected)

    def test_recording_speakers_uses_authenticated_binary_body_and_expected_configuration(self):
        engine = server.Engine()
        engine.state = "ok"
        engine.diarizer = Mock(mode="recording", recording_configuration="fixture-recording")
        engine.diarizer.recording_activity.return_value = [{"start_ms": 0, "end_ms": 100, "speaker": "2"}]
        audio = io.BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0" * 3200)
        metadata = json.dumps([{"start_ms": 0, "end_ms": 100, "speaker_local_id": "1"}]).encode()
        body = metadata + audio.getvalue()
        environment = {"RECORDER_INFERENCE_TOKEN": "fixture-token", "RECORDER_INFERENCE_TOKEN_FILE": ""}
        with patch.dict(os.environ, environment):
            handler = server.create_handler(engine)
            for token, clustering, status in (
                ("wrong-token", "fixture-recording", 401),
                ("fixture-token", "different-recording", 409),
                ("fixture-token", "fixture-recording", 200),
            ):
                incoming, outgoing = socket.socketpair()
                headers = (f"POST /v1/recording-speakers HTTP/1.1\r\nHost: localhost\r\n"
                           f"Authorization: Bearer {token}\r\nX-Speaker-Clustering: {clustering}\r\n"
                           f"X-Segment-Metadata-Bytes: {len(metadata)}\r\n"
                           f"Content-Type: application/octet-stream\r\nContent-Length: {len(body)}\r\n\r\n")
                with incoming, outgoing, contextlib.redirect_stdout(io.StringIO()):
                    outgoing.sendall(headers.encode() + body)
                    handler(incoming, ("127.0.0.1", 0), None)
                    response = HTTPResponse(outgoing)
                    response.begin()
                    self.assertEqual(response.status, status)
                    decoded = json.load(response)
                if status == 200:
                    self.assertEqual(decoded["labels"], ["0"])
                    self.assertEqual(decoded["speaker_clustering"], "fixture-recording")
        self.assertEqual(engine.diarizer.recording_activity.call_count, 1)

    def test_invalid_duration_limit_is_reported_before_listening(self):
        prefix = "private-invalid-duration"
        for value in (prefix, "0"):
            with self.subTest(value=value):
                result = subprocess.run([sys.executable, "server.py", "serve"],
                                        cwd=Path(__file__).resolve().parents[1],
                                        env=os.environ | {"RECORDER_MAX_AUDIO_SECONDS": value},
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stderr, "")
                self.assertNotIn(prefix, result.stdout)
                event = json.loads(result.stdout)
                self.assertEqual(event["error_code"], "inference_audio_limit_invalid")
                self.assertEqual(event["error_message"], "RECORDER_MAX_AUDIO_SECONDS 必须是正整数。")

    def test_rejected_requests_use_safe_json_and_matching_log(self):
        engine = server.Engine()
        environment = {"RECORDER_INFERENCE_TOKEN": "", "RECORDER_INFERENCE_TOKEN_FILE": ""}
        cases = (
            ("OPTIONS", "/private-route", 501, "http_method_unsupported"),
            ("GET", "/private-route", 404, "not_found"),
            ("GET", "/metrics", 401, "metrics_auth"),
            ("GET", "/healthz", 503, "model_unavailable"),
            ("POST", "/v1/transcribe", 503, "model_loading"),
            ("POST", "/v1/voiceprint", 503, "model_loading"),
            ("POST", "/v1/voice-confirmation", 503, "model_loading"),
        )
        with patch.dict(os.environ, environment), patch.object(server, "METRICS_TOKEN", "monitor-token"):
            handler = server.create_handler(engine)
            for method, path, status, code in cases:
                with self.subTest(method=method, path=path):
                    log = io.StringIO()
                    socket_in, socket_out = socket.socketpair()
                    with socket_in, socket_out, contextlib.redirect_stdout(log):
                        socket_out.sendall(f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n"
                                           f"X-Inference-Call-ID: {'D' * 26}\r\n"
                                           "Authorization: Bearer private-token\r\nConnection: close\r\n\r\n".encode())
                        handler(socket_in, ("127.0.0.1", 0), None)
                        response = HTTPResponse(socket_out)
                        response.begin()
                        self.assertEqual(response.status, status)
                        self.assertEqual(response.headers.get_content_type(), "application/json")
                        body = response.read().decode()
                        payload = json.loads(body)
                    event = json.loads(log.getvalue())
                    self.assertEqual(payload["code"], code)
                    self.assertEqual(event["error_code"], code)
                    self.assertEqual(event["error_message"], payload["message"])
                    self.assertEqual(event["inference_call_id"], "D" * 26)
                    self.assertNotIn("private-", body + log.getvalue())

    def test_service_logs_exclude_raw_library_output_and_exception_contents(self):
        result = subprocess.run([sys.executable, "-c", """
import logging
import os
import server

server.configure_service_logging()
print('private-python-output', flush=True)
logging.error('private-dependency-log')
os.write(1, b'private-native-stdout\\n')
os.write(2, b'private-native-stderr\\n')
try:
    raise ValueError('private-exception')
except ValueError:
    server.InferenceHTTPServer.handle_error(None, None, None)
server.log('inference_finished', inference_call_id='D' * 26, status_code=200)
"""], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=10, check=True)
        self.assertEqual(result.stderr, "")
        self.assertNotIn("private-", result.stdout)
        fault, success = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(fault["error_code"], "inference_http_handler_failed")
        self.assertEqual(fault["error_type"], "ValueError")
        self.assertEqual(success["inference_call_id"], "D" * 26)
        self.assertEqual(success["status_code"], 200)

    def test_valid_correlation_headers_are_projected(self):
        trace_id, span_id = "a" * 32, "b" * 16
        self.assertEqual(
            correlation_fields({
                "traceparent": f"00-{trace_id}-{span_id}-01",
                "X-Job-ID": "c" * 32,
                "X-Inference-Call-ID": "D" * 26,
                "X-Recording-Session-ID": "e" * 32,
                "Authorization": "Bearer should-never-appear",
            }),
            {"trace_id": trace_id, "parent_span_id": span_id, "job_id": "c" * 32,
             "inference_call_id": "D" * 26, "recording_session_id": "e" * 32},
        )

    def test_malformed_identifiers_are_not_emitted_in_logs(self):
        self.assertEqual(correlation_fields({
            "traceparent": "00-" + "0" * 32 + "-" + "b" * 16 + "-01",
            "X-Job-ID": "user-supplied text",
            "X-Inference-Call-ID": "Header:\nprivate input",
            "X-Recording-Session-ID": "human readable recording name",
        }), {})

    def test_closed_peer_during_response_headers_is_not_counted_as_success(self):
        engine = server.Engine()
        log = io.StringIO()
        vector = [1] + [0] * 191
        payload = json.dumps({"version": 1, "probe": vector, "references": [vector]}).encode()
        call_id = "D" * 26
        request = ("POST /v1/voice-match HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {len(payload)}\r\nX-Inference-Call-ID: {call_id}\r\n"
                   "Authorization: Bearer test-token\r\nConnection: close\r\n\r\n").encode() + payload
        connection, client = socket.socketpair()
        configuration = {"RECORDER_INFERENCE_TOKEN": "test-token", "RECORDER_INFERENCE_TOKEN_FILE": ""}
        with connection, client, patch.dict(os.environ, configuration), contextlib.redirect_stdout(log):
            client.sendall(request)
            client.close()
            server.create_handler(engine)(connection, ("127.0.0.1", 0), None)

        entry = json.loads(log.getvalue())
        self.assertEqual(entry["event"], "inference_response_undelivered")
        self.assertEqual(entry["error_code"], "inference_response_disconnected")
        self.assertEqual(entry["error_message"], "发送推理响应时连接已断开。")
        self.assertEqual(entry["result_status_code"], 200)
        self.assertEqual(entry["inference_call_id"], call_id)
        self.assertNotIn("test-token", log.getvalue())
        self.assertNotIn("probe", log.getvalue())
        total = "recorder_inference_requests_total"
        self.assertEqual(engine.metrics.registry.get_sample_value(total, {"operation": "voice_match", "outcome": "succeeded"}), 0)
        self.assertEqual(engine.metrics.registry.get_sample_value(total, {"operation": "voice_match", "outcome": "undelivered"}), 1)

    def test_invalid_token_file_does_not_start_a_handler(self):
        with TemporaryDirectory() as directory:
            path = Path(directory, "private-token-file")
            for token, contents, reason in (
                ("secret-input", None, "configure either"),
                ("", None, "cannot read"),
                ("", "\n", "is empty"),
                ("", "secret-input\nsecond line", "line break"),
            ):
                if contents is not None:
                    path.write_text(contents, encoding="utf-8")
                with self.subTest(reason=reason), patch.dict(os.environ, {
                    "RECORDER_INFERENCE_TOKEN": token, "RECORDER_INFERENCE_TOKEN_FILE": str(path),
                }):
                    with self.assertRaisesRegex(ValueError, reason) as failure:
                        server.create_handler(server.Engine())
                    self.assertNotIn("private-token-file", str(failure.exception))
                    self.assertNotIn("secret-input", str(failure.exception))
