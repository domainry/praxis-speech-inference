import contextlib
import io
import json
import os
import socket
import unittest
import wave
from http.client import HTTPResponse
from unittest.mock import Mock, patch

import server
import tracing


class ServerlessAdaptationTest(unittest.TestCase):
    def test_configured_listen_port_falls_back_to_platform_port(self):
        with patch.dict(os.environ, {"PORT": "9000"}, clear=True):
            self.assertEqual(server.configured_listen_port(), 9000)
        with patch.dict(os.environ, {"RECORDER_INFERENCE_PORT": "18081", "PORT": "9000"}, clear=True):
            self.assertEqual(server.configured_listen_port(), 18081)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(server.configured_listen_port(), 8000)

    def test_livez_returns_200_even_while_models_are_loading(self):
        engine = server.Engine()
        self.assertEqual(engine.state, "loading")
        env = {"RECORDER_INFERENCE_TOKEN": "", "RECORDER_INFERENCE_TOKEN_FILE": ""}
        with patch.dict(os.environ, env):
            handler = server.create_handler(engine)
            incoming, outgoing = socket.socketpair()
            with incoming, outgoing:
                outgoing.sendall(b"GET /livez HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                handler(incoming, ("127.0.0.1", 0), None)
                response = HTTPResponse(outgoing)
                response.begin()
                self.assertEqual(response.status, 200)
                self.assertEqual(json.load(response), {"status": "alive"})

    def test_validate_audio_url_enforces_https_ssrf_and_allowlist(self):
        with patch.dict(os.environ, {"RECORDER_ALLOWED_AUDIO_URL_HOSTS": ".s3.amazonaws.com,cdn.example.com"}, clear=True):
            self.assertEqual(
                server.validate_audio_url("https://my-bucket.s3.amazonaws.com/a.wav?sig=1"),
                "https://my-bucket.s3.amazonaws.com/a.wav?sig=1",
            )
            self.assertEqual(
                server.validate_audio_url("https://cdn.example.com/clip.wav"),
                "https://cdn.example.com/clip.wav",
            )
            with self.assertRaises(server.InferenceError) as http_err:
                server.validate_audio_url("http://my-bucket.s3.amazonaws.com/a.wav")
            self.assertEqual((http_err.exception.status, http_err.exception.code), (400, "invalid_audio_url"))

            with self.assertRaises(server.InferenceError) as meta_err:
                server.validate_audio_url("https://169.254.169.254/latest/meta-data/")
            self.assertEqual((meta_err.exception.status, meta_err.exception.code), (400, "invalid_audio_url"))

            with self.assertRaises(server.InferenceError) as host_err:
                server.validate_audio_url("https://evil.example.org/a.wav")
            self.assertEqual((host_err.exception.status, host_err.exception.code), (403, "audio_url_host_not_allowed"))

    def test_transcribe_accepts_presigned_audio_url_json(self):
        engine = server.Engine()
        engine.state = "ok"
        engine.model = Mock()
        engine.model.generate.return_value = [{"sentence_info": [{"start": 0, "end": 100, "text": "云端音频。", "spk": 0}]}]

        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0" * 3200)
        wav_bytes = wav_buf.getvalue()

        def fake_download(_url, target_file, _max_bytes, timeout=60):
            target_file.write(wav_bytes)
            target_file.flush()
            return len(wav_bytes)

        body = json.dumps({"audio_url": "https://bucket.s3.amazonaws.com/test.wav", "recording_ms": 100}).encode()
        headers = (
            f"POST /v1/transcribe HTTP/1.1\r\nHost: localhost\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
        ).encode()
        env = {
            "RECORDER_INFERENCE_TOKEN": "",
            "RECORDER_INFERENCE_TOKEN_FILE": "",
            "RECORDER_ALLOWED_AUDIO_URL_HOSTS": ".s3.amazonaws.com",
        }
        buf = io.StringIO()
        with (
            patch.dict(os.environ, env),
            patch.object(server, "aliyun_asr_enabled", return_value=False),
            patch.object(server, "download_audio_url", side_effect=fake_download),
            contextlib.redirect_stdout(buf),
        ):
            handler = server.create_handler(engine)
            incoming, outgoing = socket.socketpair()
            with incoming, outgoing:
                outgoing.sendall(headers + body)
                handler(incoming, ("127.0.0.1", 0), None)
                response = HTTPResponse(outgoing)
                response.begin()
                self.assertEqual(response.status, 200)
                result = json.load(response)
        self.assertEqual(result["segments"][0]["text"], "云端音频。")
        lines = [json.loads(line) for line in buf.getvalue().splitlines()]
        self.assertEqual(lines[0]["event"], "inference_started")
        self.assertEqual(lines[0]["input_mode"], "audio_url")

    def test_flush_tracing_is_safe_when_disabled(self):
        tracing.flush_tracing()


if __name__ == "__main__":
    unittest.main()
