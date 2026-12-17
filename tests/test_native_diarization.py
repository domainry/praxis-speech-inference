import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from native_diarization import NativeSpeakerDiarizer, ResidentVoiceWorker, SpeakerDiarizationError, configured_speaker_diarizers
from server import Engine, InferenceError, align_recording, transcribe
from speakers import DEFAULT_CLUSTERING
from speech_confirmation import SpeechActivity


class SpeakerDiarizationTest(unittest.TestCase):
    def test_confirmation_worker_requires_a_boolean(self):
        worker = ResidentVoiceWorker("library", "weights")
        for value in (0, 1, None, "false", [], {}):
            with self.subTest(value=value), patch.object(worker, "_request", side_effect=lambda _, parse: parse(value)):
                with self.assertRaisesRegex(ValueError, "invalid confirmation result"):
                    worker.confirmation_conflict("pair.wav", 30080)

    def test_worker_rejects_incomplete_and_nonfinite_probe_scores(self):
        worker = ResidentVoiceWorker("library", "weights")
        for value in ([.4, .7], [.4, True, .1], [.5, .4, float("nan")], [1.2, .1, .1], .5):
            with self.subTest(value=value), patch.object(worker, "_request", side_effect=lambda _, parse: parse(value)):
                with self.assertRaisesRegex(ValueError, "invalid voice probe scores"):
                    worker.voice_probe_scores("probe.wav", 0, 48000)

    def test_native_runner_has_bounded_execution_and_current_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            executable, weights = (Path(directory) / name for name in ("diarize", "model.gguf"))
            executable.write_text("fixture")
            executable.chmod(0o700)
            weights.write_bytes(b"model")

            with patch.dict(os.environ, {"RECORDER_DIARIZATION_BINARY": str(executable),
                                        "RECORDER_DIARIZATION_MODEL_FILE": ""}):
                with self.assertRaisesRegex(SpeakerDiarizationError, "同时配置"):
                    configured_speaker_diarizers()

            runner = NativeSpeakerDiarizer(executable, weights)

            def run(command, **options):
                self.assertEqual(command[:5], [str(executable.resolve()), "diarize", "/audio.wav", "--model", str(weights.resolve())])
                self.assertEqual(command[5:9], ["--device", "cpu", "--preset", "v3-offline"])
                self.assertEqual(options["timeout"], 120)
                self.assertEqual(options["env"], {"PATH": os.defpath})
                output = Path(command[-1])
                output.write_text(json.dumps({"segments": [{"speaker": 1, "start": 0.2, "end": 1.1}]}))

            with patch("native_diarization.subprocess.run", side_effect=run) as process:
                self.assertEqual(runner.activity("/audio.wav", 1000),
                                 [{"speaker": "1", "start_ms": 200, "end_ms": 1000}])
                weights.write_bytes(b"new-model")
                with self.assertRaisesRegex(SpeakerDiarizationError, "已更新"):
                    runner.activity("/audio.wav", 1000)
                self.assertEqual(process.call_count, 1)
            self.assertNotEqual(runner.configuration, NativeSpeakerDiarizer(executable, weights).configuration)

    def test_recording_mode_and_native_voice_guard_are_independent_at_startup(self):
        configuration = {"RECORDER_DIARIZATION_BINARY": "/diarize", "RECORDER_DIARIZATION_MODEL_FILE": "/model",
                         "RECORDER_DIARIZATION_MODE": "recording", "RECORDER_VOICE_NATIVE_GUARD": "true"}
        recording, guard = Mock(configuration="window", recording_configuration="whole"), Mock()
        guard.voice_ready.return_value = True
        with patch.dict(os.environ, configuration, clear=True), \
                patch("native_diarization.NativeSpeakerDiarizer", side_effect=[recording, guard]) as native, \
                patch("server.configured_speech_confirmation"), patch("server.configured_overlap_detector"), \
                patch("server.load_qwen3_asr_model", return_value=None), \
                patch("server.load_secondary_speaker_model", return_value=None), \
                patch("server.load_model") as load_model:
            engine = Engine()
            engine.warm()
            self.assertEqual(engine.state, "ok")
            self.assertIs(engine.diarizer, recording)
            self.assertIs(engine.quiet_diarizer, guard)
            guard.warm_voice.assert_called_once_with()
            recording.warm_voice.assert_not_called()
            self.assertTrue(engine.voiceprint_ready())
            self.assertEqual([item.args for item in native.call_args_list],
                             [("/diarize", "/model", "recording"), ("/diarize", "/model", "quiet_voice")])
            load_model.assert_called_once_with(merge_fragments=False)

        with patch.dict(os.environ, {"RECORDER_VOICE_NATIVE_GUARD": "true"}, clear=True):
            with self.assertRaisesRegex(SpeakerDiarizationError, "同时配置"):
                configured_speaker_diarizers()

    def test_configured_transcription_preserves_text_time_and_confidence(self):
        model = Mock()
        model.generate.return_value = [{"sentence_info": [
            {"start": 0, "end": 1100, "spk": 4, "text": "先说第一件事。", "confidence": 0.8},
            {"start": 1500, "end": 2700, "spk": 4, "text": "再说第二件事。"},
        ]}]
        diarizer = Mock(configuration="track-test")
        diarizer.activity.return_value = [
            {"start_ms": 0, "end_ms": 1100, "speaker": "1"},
            {"start_ms": 1500, "end_ms": 2700, "speaker": "2"},
        ]

        with patch("server.wav_duration", return_value=3000):
            baseline = transcribe(model, "/audio.wav")
            candidate = transcribe(model, "/audio.wav", diarizer)
            diarizer.activity.side_effect = SpeakerDiarizationError("无法生成轨道")
            with self.assertRaises(InferenceError) as failure:
                transcribe(model, "/audio.wav", diarizer)

        self.assertEqual((failure.exception.status, failure.exception.code), (502, "speaker_diarization_failed"))
        self.assertEqual(candidate["parameters"]["speaker_clustering"], "track-test")
        self.assertEqual([row["speaker_local_id"] for row in baseline["segments"]], ["4", "4"])
        self.assertEqual([row["speaker_local_id"] for row in candidate["segments"]], ["0", "1"])
        for original, adapted in zip(baseline["segments"], candidate["segments"]):
            for field in ("start_ms", "end_ms", "text", "confidence"):
                self.assertEqual(original[field], adapted[field])

    def test_native_timeout_is_a_recoverable_diarization_error(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "diarize"
            executable.touch(mode=0o700)
            engine = NativeSpeakerDiarizer(executable, executable)
            with patch("native_diarization.subprocess.run", side_effect=subprocess.TimeoutExpired("diarize", 120)):
                with self.assertRaisesRegex(SpeakerDiarizationError, "超时"):
                    engine.activity("/audio.wav", 1000)

    def test_voice_worker_requires_an_explicit_ready_message_and_bounds_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "worker.py"
            script.write_text("""
import socket, sys, time
with socket.socket(fileno=int(sys.argv[1])) as peer:
    if sys.argv[2] == 'stall':
        time.sleep(10)
    elif sys.argv[2] == 'invalid':
        peer.sendall(b'false\\n')
""")
            with patch("native_diarization.VOICE_WORKER_PATH", script):
                for case in ("invalid", "eof", "stall"):
                    with self.subTest(case=case), patch("native_diarization.QUIET_VOICE_STARTUP_SECONDS",
                                                       0.1 if case == "stall" else 3):
                        worker = ResidentVoiceWorker(case, "weights")
                        with self.assertRaisesRegex(SpeakerDiarizationError, "启动失败") as error:
                            worker.warm()
                        self.assertIsInstance(error.exception.__cause__, TimeoutError if case == "stall" else ValueError)
                        self.assertFalse(worker.ready())
                        self.assertIsNone(worker.process)
                        self.assertIsNone(worker.connection)
                        self.assertIsNone(worker.responses)
                        worker.close()

    def test_voice_worker_separates_slow_loading_from_scoring_and_recovers_after_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "worker.py"
            script.write_text("""
import socket, sys, time
with socket.socket(fileno=int(sys.argv[1])) as peer, peer.makefile('rb') as requests:
    time.sleep(0.25)
    peer.sendall(b'ready\\n')
    for line in requests:
        peer.sendall(b'{"segments":[]}\\n')
""")
            with patch("native_diarization.VOICE_WORKER_PATH", script), \
                    patch("native_diarization.QUIET_VOICE_TIMEOUT_SECONDS", 0.15):
                worker = ResidentVoiceWorker("library", "weights")
                try:
                    self.assertFalse(worker.ready())
                    worker.warm()
                    self.assertTrue(worker.ready())
                    initial = worker.process
                    worker.warm()
                    self.assertIs(worker.process, initial)
                    initial.terminate()
                    initial.wait(timeout=3)
                    self.assertFalse(worker.ready())
                    self.assertEqual(worker.activity("/audio.wav", 1000), [])
                    self.assertTrue(worker.ready())
                    self.assertIsNot(worker.process, initial)
                finally:
                    worker.close()
                self.assertFalse(worker.ready())

    def test_voice_worker_reuses_process_and_recovers_after_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "worker.py"
            script.write_text("""
import json, socket, sys, time
with socket.socket(fileno=int(sys.argv[1])) as peer, peer.makefile('rb') as requests:
    peer.sendall(b'ready\\n')
    for line in requests:
        audio = json.loads(line)
        if isinstance(audio, dict):
            assert audio == {'audio': '/audio.wav', 'start': 160, 'end': 48000}
            peer.sendall(b'[0.625,0.3,0.25]\\n')
            continue
        if audio == '/slow.wav':
            time.sleep(10)
        speaker = 2 if audio == '/other.wav' else 1
        result = {"segments": [{"speaker": speaker, "start": 0.2, "end": 1.1}]}
        peer.sendall(json.dumps(result).encode() + b'\\n')
""")
            with patch("native_diarization.VOICE_WORKER_PATH", script):
                worker = ResidentVoiceWorker("library", "weights")
                try:
                    self.assertEqual(worker.activity("/audio.wav", 1000),
                                     [{"speaker": "1", "start_ms": 200, "end_ms": 1000}])
                    process = worker.process
                    self.assertEqual(worker.voice_probe_scores("/audio.wav", 160, 48000), (0.625, 0.3, 0.25))
                    self.assertEqual(worker.activity("/other.wav", 1200),
                                     [{"speaker": "2", "start_ms": 200, "end_ms": 1100}])
                    self.assertIs(worker.process, process)
                    with patch("native_diarization.QUIET_VOICE_TIMEOUT_SECONDS", 0.02):
                        with self.assertRaises(SpeakerDiarizationError):
                            worker.activity("/slow.wav", 1000)
                    self.assertIsNone(worker.process)
                    self.assertFalse(worker.ready())
                    self.assertIsNotNone(process.returncode)
                    self.assertEqual(worker.activity("/audio.wav", 1000)[0]["speaker"], "1")
                    replacement = worker.process
                    self.assertIsNot(replacement, process)
                finally:
                    worker.close()
                self.assertIsNone(worker.process)
                self.assertIsNotNone(replacement.returncode)
                with self.assertRaisesRegex(SpeakerDiarizationError, "已经停止"):
                    worker.activity("/audio.wav", 1000)

    def test_recording_mode_keeps_default_clustering_outside_its_duration_range(self):
        class Model:
            def cb_model(self, *, merge_fragments=False):
                return 0 if merge_fragments else 1

            def generate(self, **kwargs):
                return [{"sentence_info": [{"start": 0, "end": 900, "spk": self.cb_model(), "text": "测试"}]}]

        model = Model()
        diarizer = Mock(mode="recording", recording_configuration="whole")
        diarizer.use_recording.side_effect = lambda duration, limit: duration <= min(3600, limit) * 1000
        with patch("server.wav_duration", return_value=1000):
            for duration, whole in [(0, False), (330_000, False), (330_001, True), (3_600_000, True),
                                    (3_600_001, False), (500_000, True), (1000, False)]:
                with self.subTest(duration=duration):
                    result = transcribe(model, "/audio.wav", diarizer, recording_ms=duration)
                    self.assertEqual(result["parameters"]["speaker_clustering"], "whole" if whole else DEFAULT_CLUSTERING)
                    self.assertEqual(result["segments"][0]["speaker_local_id"], "1" if whole else "0")
                    self.assertEqual(model.cb_model(), 1)
            limited = transcribe(model, "/audio.wav", diarizer, max_seconds=350, recording_ms=360_000)
            self.assertEqual(limited["parameters"]["speaker_clustering"], DEFAULT_CLUSTERING)
        diarizer.activity.assert_not_called()
        diarizer.recording_activity.assert_not_called()

    def test_whole_recording_mode_defers_labels_until_alignment(self):
        model = Mock()
        model.generate.return_value = [{"sentence_info": [
            {"start": 0, "end": 1000, "spk": 4, "text": "第一段"},
            {"start": 2000, "end": 3000, "spk": 9, "text": "同一人再次发言"},
        ]}]
        diarizer = Mock(configuration="window", recording_configuration="whole")
        diarizer.use_recording.side_effect = lambda duration, limit: duration <= limit * 1000
        diarizer.recording_activity.return_value = [
            {"start_ms": 0, "end_ms": 1000, "speaker": "1"},
            {"start_ms": 2000, "end_ms": 3000, "speaker": "1"},
        ]
        with patch("server.wav_duration", return_value=3000):
            partial = transcribe(model, "/audio.wav", diarizer, recording_ms=400_000)
            self.assertEqual(partial["parameters"]["speaker_clustering"], "whole")
            self.assertEqual([row["speaker_local_id"] for row in partial["segments"]], ["4", "9"])
            diarizer.activity.assert_not_called()
            metadata = [{key: row[key] for key in ("start_ms", "end_ms", "speaker_local_id")} for row in partial["segments"]]
            result = align_recording(diarizer, "/audio.wav", json.dumps(metadata).encode(), 3600)
            self.assertEqual((result["speaker_clustering"], result["labels"]), ("whole", ["0", "0"]))
            metadata[0]["end_ms"] = 3001
            with self.assertRaisesRegex(InferenceError, "invalid_alignment_segments"):
                align_recording(diarizer, "/audio.wav", json.dumps(metadata).encode(), 3600)
            self.assertEqual(diarizer.recording_activity.call_count, 1)

    def test_recording_pause_with_a_weak_pulse_preserves_words_and_keeps_new_speech(self):
        model = Mock()
        model.vad_model.vad_opts.max_end_silence_time = 800
        model.vad_model.vad_opts.sil_to_speech_time_thres = 150
        model.generate.return_value = [{"sentence_info": [{
            "start": 0, "end": 3500, "spk": 1, "text": "甲乙。", "raw_text": "甲 乙",
            "timestamp": [[0, 200], [3200, 3500]],
        }]}]
        diarizer = Mock(mode="recording", recording_configuration="whole")
        diarizer.use_recording.return_value = True
        confirmation = Mock()
        weak = np.array([96, 1504, 1536, 3328])
        with patch("server.wav_duration", return_value=3500):
            for strong, expected in [
                    ([96, 3328], [(0, 200, "甲"), (3200, 3500, "乙。")]),
                    ([96, 1504, 3328], [(0, 3500, "甲乙。")])]:
                confirmation.activity.return_value = SpeechActivity(weak, np.array(strong))
                result = transcribe(model, "/audio.wav", diarizer, recording_ms=400_000,
                                    speech_confirmation=confirmation)
                self.assertEqual([(r["start_ms"], r["end_ms"], r["text"]) for r in result["segments"]], expected)

    def test_whole_recording_splits_verified_words_at_the_models_silence_threshold(self):
        model = Mock()
        model.vad_model.vad_opts.max_end_silence_time = 800
        model.generate.return_value = [{"sentence_info": [{
            "start": 50, "end": 1600, "spk": 3, "text": "甲乙 C。", "raw_text": "甲 乙 C",
            "timestamp": [[50, 200], [1000, 1200], [1200, 1600]], "confidence": .8,
        }]}]
        diarizer = Mock(configuration="window", recording_configuration="whole")
        diarizer.use_recording.return_value = True
        speech_confirmation = Mock()
        speech_confirmation.activity.return_value = SpeechActivity(np.asarray([110, 1200]), np.array([]))
        with patch("server.wav_duration", return_value=3000):
            baseline = transcribe(model, "/audio.wav")
            result = transcribe(model, "/audio.wav", diarizer, recording_ms=400_000, speech_confirmation=speech_confirmation)
            speech_confirmation.activity.return_value = SpeechActivity(np.asarray([110, 570, 1200]), np.array([]))
            speech_in_pause = transcribe(model, "/audio.wav", diarizer, recording_ms=400_000, speech_confirmation=speech_confirmation)
            speech_confirmation.activity.return_value = SpeechActivity(np.asarray([110, 1200]), np.array([]))
            model.generate.return_value[0]["sentence_info"][0]["raw_text"] = "甲 错 C"
            mismatch = transcribe(model, "/audio.wav", diarizer, recording_ms=400_000, speech_confirmation=speech_confirmation)
        self.assertEqual([row["text"] for row in baseline["segments"]], ["甲乙 C。"])
        self.assertEqual(speech_in_pause["segments"], baseline["segments"])
        self.assertEqual(mismatch["segments"], baseline["segments"])
        self.assertEqual(result["segments"], [
            {"start_ms": 50, "end_ms": 200, "text": "甲", "speaker_local_id": "3", "confidence": .8},
            {"start_ms": 1000, "end_ms": 1600, "text": "乙 C。", "speaker_local_id": "3", "confidence": .8},
        ])
        self.assertTrue(model.generate.call_args.kwargs["return_raw_text"])
