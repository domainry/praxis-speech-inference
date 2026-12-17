import tempfile
import unittest
import wave
from email.message import Message
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch

from native_voice_worker import DiarizationModel, PAIR_PAUSE, distinct_majorities, peak_second_speaker, voice_probe_scores
from server import InferenceError, review_confirmation
from speaker_overlap import FRAME_SHIFT_SAMPLES, SpeakerOverlapDetector
from voiceprint import (GUARDED_QUALITY_VERSION, MIN_SAMPLE_MS, SAMPLE_RATE, InvalidVoiceProbe, SampleRejected,
                        extract_voiceprint, write_pcm_wav)


class VoiceprintContextTest(unittest.TestCase):
    def test_confirmation_requires_both_orders_and_exclusive_track_support(self):
        model = DiarizationModel.__new__(DiarizationModel)
        model.frame_ms = 10
        first, second = np.full(1880*16, 150, dtype="<i2"), np.full(5000*16, -600, dtype="<i2")
        tracks = {"segments": [{"speaker": 1, "start": 0, "end": 1.6},
                               {"speaker": 2, "start": 2.18, "end": 7.0}]}
        model._activity = Mock(return_value=tracks)
        forward = np.zeros((718, 3))
        forward[:188, 0] = .8
        forward[188:218, 2] = 1  # The separator is never evidence.
        forward[218:, 1] = .7
        backward = np.zeros_like(forward)
        backward[:500, 1] = .7
        backward[530:, 2] = .4
        with tempfile.NamedTemporaryFile(suffix=".wav") as file:
            write_pcm_wav(file, np.concatenate((first, second)))
            file.flush()
            model.probabilities = Mock(side_effect=[forward, backward])
            self.assertTrue(model.confirmation_conflict(file.name, len(first)))
            for call, (a, b) in zip(model.probabilities.call_args_list, [(first, second), (second, first)]):
                self.assertTrue(call.kwargs["full_attention"])
                np.testing.assert_array_equal(call.args[0], np.concatenate((a, np.zeros(PAIR_PAUSE), b)))
            backward[530:, 1] = .5
            model.probabilities = Mock(side_effect=[forward, backward])
            self.assertFalse(model.confirmation_conflict(file.name, len(first)))
            forward[:188:10, 0] = .3  # High mean but no sustained run of 200 ms.
            model.probabilities = Mock(side_effect=[forward])
            self.assertFalse(model.confirmation_conflict(file.name, len(first)))
            model._activity.assert_called_once()
        tracks["segments"].append({"speaker": 3, "start": 0, "end": .66})
        self.assertFalse(distinct_majorities(tracks, 1880, 7180))

    def test_weak_merged_opening_needs_two_stronger_candidate_first_passes(self):
        model = DiarizationModel.__new__(DiarizationModel)
        model._activity = Mock(side_effect=AssertionError("unexpected activity pass"))
        first = np.full(240 * 16, 120, dtype="<i2")
        second = np.full(2500 * 16, -360, dtype="<i2")
        silence = np.zeros(PAIR_PAUSE, dtype="<i2")
        with tempfile.NamedTemporaryFile(suffix=".wav") as file:
            write_pcm_wav(file, np.concatenate((first, second)))
            file.flush()
            for cadence in (10, 80):
                model.frame_ms = cadence
                centers = np.arange(cadence / 2, 3040, cadence)
                forward = np.zeros((len(centers), 3))
                forward[centers < 240, 0] = .25
                forward[centers >= 540, 0] = .94
                backward = np.zeros_like(forward)
                backward[centers < 2500, 1] = .92
                backward[centers >= 2800] = [.39, .05, 0]
                stream = np.zeros_like(forward)
                stream[centers < 2500, 2] = .96
                stream[centers >= 2800] = [0, .51, .07]
                model.probabilities = Mock(side_effect=[forward, backward, stream])
                self.assertTrue(model.confirmation_conflict(file.name, len(first)))
                calls = model.probabilities.call_args_list
                self.assertEqual([call.kwargs["full_attention"] for call in calls], [True, True, False])
                for call in calls[1:]:
                    np.testing.assert_array_equal(call.args[0], np.concatenate((second, silence, first)))
                for scores in ([0, .5, .01], [0, .56, .34], [0, .1, .75], [0, .8, .8]):
                    changed = stream.copy()
                    changed[centers >= 2800] = scores
                    model.probabilities = Mock(side_effect=[forward, backward, changed])
                    self.assertFalse(model.confirmation_conflict(file.name, len(first)))
                interrupted = stream.copy()
                interrupted[np.argmin(abs(centers - 2920))] = [0, .1, .8]
                model.probabilities = Mock(side_effect=[forward, backward, interrupted])
                self.assertFalse(model.confirmation_conflict(file.name, len(first)))

    def test_weak_opening_does_not_override_a_clear_or_already_separate_track(self):
        model = DiarizationModel.__new__(DiarizationModel)
        model.frame_ms = 10
        for duration, opening in ((1800, [.25, .01]), (240, [.7, .1]), (240, [.01, .3]), (240, [.2, .2])):
            with self.subTest(duration=duration, opening=opening), tempfile.NamedTemporaryFile(suffix=".wav") as file:
                write_pcm_wav(file, np.ones((duration + 2500) * 16, dtype="<i2"))
                file.flush()
                forward = np.zeros(((duration + 2800) // 10, 2))
                forward[:duration // 10] = opening
                forward[-250:, 0] = .9
                model.probabilities = Mock(side_effect=[forward])
                self.assertFalse(model.confirmation_conflict(file.name, duration * 16))
                model.probabilities.assert_called_once()

    def test_confirmation_requires_an_exact_split_and_never_returns_an_embedding(self):
        guard = Mock(configuration="guard")
        guard.confirmation_conflict.return_value = True
        with tempfile.NamedTemporaryFile(suffix=".wav") as file:
            write_pcm_wav(file, np.zeros(4080 * 16, dtype="<i2"))
            file.flush()
            for values in ([], ["bad"], ["30080", "30080"], ["3839"], ["30081"], ["80001"]):
                headers = Message()
                for value in values:
                    headers["X-Voice-Confirmation-Samples"] = value
                with self.subTest(values=values), self.assertRaises(InvalidVoiceProbe):
                    review_confirmation(guard, file.name, headers)
            guard.confirmation_conflict.assert_not_called()
            headers = Message()
            headers["X-Voice-Confirmation-Samples"] = "30080"
            with self.assertRaises(InferenceError) as unavailable:
                review_confirmation(None, file.name, headers)
            self.assertEqual(unavailable.exception.status, 503)
            result = review_confirmation(guard, file.name, headers)
            guard.confirmation_conflict.assert_called_once_with(file.name, 30080)
            self.assertTrue(result["conflict"])
            self.assertEqual(result["confirmation_revision"], 2)
            self.assertNotIn("embedding", result)

    def test_cropped_overlap_needs_support_during_the_same_interval(self):
        context = np.zeros((401, 3))
        exact = np.zeros((301, 3))
        context[:, 0] = exact[:, 0] = .95
        start, end = 50 * 160, 350 * 160
        exact[50:70, 1] = .70
        context[220:240, 2] = .50
        self.assertEqual(voice_probe_scores(context, start, end, 10, exact), (.50, 0, 0))
        # Track IDs can change between model runs. Compare overlap probabilities.
        context[100:120, 2] = .40
        self.assertAlmostEqual(voice_probe_scores(context, start, end, 10, exact)[1], .70)
        context[220:240, 2] = .80
        self.assertEqual(voice_probe_scores(context, start, end, 10)[0], .80)

    def test_cropped_turn_requires_two_sustained_unique_leaders_without_padding(self):
        for frame_ms, count in ((10, 20), (80, 3)):
            with self.subTest(frame_ms=frame_ms):
                samples = 100 * frame_ms * 16
                context = np.zeros((100, 3))
                isolated = np.zeros((101, 3))
                isolated[:40, 0] = .9
                isolated[101 - count:, 2] = .8

                def score():
                    return voice_probe_scores(context, 0, samples, frame_ms, isolated)[2]

                self.assertEqual(score(), 0)
                isolated[100 - count, 2] = .75
                self.assertEqual(score(), .75)
                isolated[100 - count, 0] = .75
                self.assertEqual(score(), 0)
                isolated[100 - count, 0] = 0
                isolated[99, 2] = .50
                self.assertEqual(score(), .50)

    def test_native_probe_rechecks_only_the_exact_original_pcm_when_context_exists(self):
        model = DiarizationModel.__new__(DiarizationModel)
        model.frame_ms = 10
        inputs = []

        def measure(samples, *, full_attention):
            self.assertTrue(full_attention)
            inputs.append(samples.copy())
            return np.zeros((len(samples) // 160 + 1, 2))

        model.probabilities = measure
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "probe.wav")
            pcm = np.arange(64000, dtype="<i2")
            write_pcm_wav(path, pcm)
            model.voice_probe_scores(path, 0, len(pcm))
            self.assertEqual(len(inputs), 1)
            model.voice_probe_scores(path, 3050, 51234)
            self.assertEqual(len(inputs), 3)
            np.testing.assert_array_equal(inputs[1], pcm)
            np.testing.assert_array_equal(inputs[2], pcm[3050:51234])

    def test_short_probe_is_rejected_before_quality_checks_even_with_long_context(self):
        minimum = MIN_SAMPLE_MS * SAMPLE_RATE // 1000
        center = 100 + np.arange(minimum // FRAME_SHIFT_SAMPLES) * FRAME_SHIFT_SAMPLES
        detector = Mock()
        detector.inspect_probe.return_value = ([(center, np.ones(center.size))], False, 0)
        model = Mock(spk_kwargs={})
        model.inference.return_value = [{"spk_embedding": torch.ones(192)}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.wav"
            write_pcm_wav(str(path), np.full(minimum - 1, 300, dtype="<i2"))
            with self.assertRaisesRegex(SampleRejected, "voice_sample_duration"):
                extract_voiceprint(model, path, detector)
            write_pcm_wav(str(path), np.full(minimum + SAMPLE_RATE, 300, dtype="<i2"))
            with self.assertRaisesRegex(SampleRejected, "voice_sample_duration"):
                extract_voiceprint(model, path, detector, (0, minimum - 1))
            detector.inspect_probe.assert_not_called()
            model.inference.assert_not_called()
            measurement = extract_voiceprint(model, path, detector, (0, minimum))
            self.assertEqual(measurement["voiced_ms"], MIN_SAMPLE_MS)
            detector.inspect_probe.assert_called_once()
            model.inference.assert_called_once()

    def test_quiet_voice_requires_confirmation_on_both_views_and_keeps_original_pcm(self):
        centers = 500 + np.arange(175) * FRAME_SHIFT_SAMPLES
        single = [{"speaker": "1", "start_ms": 0, "end_ms": 3000}]
        for pcm_level, gain in ((110, 2), (50, 4), (25, 8)):
            with self.subTest(pcm_level=pcm_level, gain=gain), tempfile.TemporaryDirectory() as folder:
                pcm = np.full(48000, pcm_level, dtype="<i2")
                detector = Mock()
                detector.inspect_probe.return_value = ([(centers, np.ones(centers.size))], False, 0)
                native = Mock(configuration="quiet-guard-fixture")
                native.activity.return_value = single
                native.voice_probe_scores.return_value = (0.12, 0.0, 0.0)
                seen = []

                def embed(path, **_):
                    with wave.open(path, "rb") as audio:
                        seen.append(audio.readframes(audio.getnframes()))
                    return [{"spk_embedding": torch.ones(192)}]

                model = Mock(spk_kwargs={})
                model.inference.side_effect = embed
                path = str(Path(folder) / "quiet.wav")
                write_pcm_wav(path, pcm)
                with self.assertRaisesRegex(SampleRejected, "voice_sample_quiet"):
                    extract_voiceprint(model, path, detector)
                measurement = extract_voiceprint(model, path, detector, quiet_diarizer=native)
                self.assertTrue(measurement["low_level"])
                self.assertTrue(measurement["quality_version"].startswith("quiet-native-double-v6-"))
                self.assertEqual(seen, [pcm.tobytes()])
                np.testing.assert_array_equal(detector.inspect_probe.call_args_list[0].args[0], pcm)
                np.testing.assert_array_equal(detector.inspect_probe.call_args_list[1].args[0], pcm * gain)
                self.assertEqual(native.activity.call_count, 2)
                native.voice_probe_scores.assert_called_once_with(path, 0, len(pcm))

                native.activity.reset_mock()
                native.activity.side_effect = [single, [*single, {"speaker": "2", "start_ms": 500, "end_ms": 900}]]
                with self.assertRaisesRegex(SampleRejected, "voice_sample_quiet"):
                    extract_voiceprint(model, path, detector, quiet_diarizer=native)
                self.assertEqual(native.activity.call_count, 2)
                model.inference.assert_called_once()

    def test_quiet_speech_needs_a_shared_pause_and_single_speaker_in_both_views(self):
        start, end = 3 * SAMPLE_RATE, 6 * SAMPLE_RATE
        audio = np.full(7 * SAMPLE_RATE, 100, dtype="<i2")
        for case in ("prior", "no_pause", "short_pause", "one_view", "turn", "inside", "following",
                     "pause_inside", "native_turn", "native_overlap"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                path = str(Path(folder) / "quiet-context.wav")
                write_pcm_wav(path, audio)
                detector = SpeakerOverlapDetector.__new__(SpeakerOverlapDetector)

                def scores(view):
                    labels = np.ones(410, dtype=int)
                    labels[20:40] = 4
                    if case == "one_view" and view[0] > 100:
                        labels[20:40] = 1
                    if case == "short_pause":
                        labels[100:118] = 0
                    elif case == "pause_inside":
                        labels[195:218] = 0
                    elif case != "no_pause":
                        labels[100:120] = 0
                    if case == "turn":
                        labels[55:75] = 2
                    if case == "inside" and view[0] > 100:
                        labels[230:250] = 4
                    if case == "following":
                        labels[370:390] = 4
                    return np.log(np.eye(7)[labels] * 0.993 + 0.001)

                detector.window_scores = scores
                native = Mock(configuration="quiet-fixture")
                solo = [{"speaker": "1", "start_ms": 0, "end_ms": 7000}]
                other = {"speaker": "2", "start_ms": 150, "end_ms": 460}
                native.activity.side_effect = [solo, [*solo, other] if case == "native_turn" else solo]
                native.voice_probe_scores.side_effect = [(0.1, 0, 0), (0.6 if case == "native_overlap" else 0.1, 0, 0), (0.1, 0, 0)]
                model = Mock(spk_kwargs={})
                model.inference.return_value = [{"spk_embedding": torch.ones(192)}]
                if case != "prior":
                    with self.assertRaises(SampleRejected):
                        extract_voiceprint(model, path, detector, (start, end), native)
                    model.inference.assert_not_called()
                    continue
                result = extract_voiceprint(model, path, detector, (start, end), native)
                self.assertTrue(result["isolated_prior_overlap"] and result["low_level"])
                self.assertLessEqual(result["voiced_ms"], 3000)
                self.assertEqual([call.args[1:] for call in native.voice_probe_scores.call_args_list],
                                 [(0, len(audio)), (0, len(audio)), (start, end)])
                model.inference.assert_called_once()

    def test_rejected_parent_never_returns_embedding_and_must_verify_the_entire_span_for_a_tail(self):
        pcm = np.full(11 * SAMPLE_RATE, 100, dtype="<i2")
        single = [{"speaker": "1", "start_ms": 0, "end_ms": 11000}]
        turn = [*single, {"speaker": "2", "start_ms": 0, "end_ms": 800}]
        detector = Mock()
        detector.inspect_probe.return_value = ([], True, 0)
        model = Mock()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "merged.wav")
            write_pcm_wav(path, pcm)
            for enabled, speakers, probability, allowed in (
                (False, single, 0.1, False), (True, single, 0.1, True),
                (True, turn, 0.1, False), (True, single, 0.6, False),
            ):
                native = Mock()
                native.activity.side_effect = [single, speakers]
                native.voice_probe_scores.side_effect = [(0.1, 0, 0), (probability, 0, 0)]
                with self.assertRaisesRegex(SampleRejected, "voice_sample_overlap") as caught:
                    extract_voiceprint(model, path, detector, None, native, check_parent=enabled)
                self.assertEqual(caught.exception.tail_check_allowed, allowed)
                self.assertEqual(native.activity.call_count, 2 if enabled else 0)
                for call in native.voice_probe_scores.call_args_list:
                    self.assertEqual(call.args[1:], (0, pcm.size))
            model.inference.assert_not_called()

    def test_full_attention_rejects_overlap_before_embedding(self):
        centers = 500 + np.arange(220) * FRAME_SHIFT_SAMPLES
        detector = Mock()
        detector.inspect_probe.return_value = ([(centers, np.ones(centers.size))], False, 0)
        end = 48_000
        native = Mock(configuration="guard-fixture")
        native.activity.return_value = [{"speaker": "1", "start_ms": 0, "end_ms": 3000}]
        model = Mock()
        with tempfile.TemporaryDirectory() as folder:
            source = str(Path(folder) / "context.wav")
            write_pcm_wav(source, np.full(64_000, 300, dtype="<i2"))
            for scores, reason in (((.60, 0, 0), "voice_sample_overlap"),
                                   ((.35, .60, 0), "voice_sample_overlap"),
                                   ((.20, 0, .60), "voice_sample_speaker_turn")):
                native.voice_probe_scores.return_value = scores
                with self.assertRaisesRegex(SampleRejected, reason):
                    extract_voiceprint(model, source, detector, (0, end), native)
                native.voice_probe_scores.assert_called_once_with(source, 0, end)
                native.voice_probe_scores.reset_mock()
            model.inference.assert_not_called()

    def test_second_speaker_peak_excludes_context_and_encoder_padding(self):
        scores = np.full((1201, 8), 0.05, dtype=np.float32)
        scores[:, 0] = 0.90
        scores[:50, 1] = 0.95
        scores[-1, 1] = 0.95
        scores[100:120, 1] = 0.62
        self.assertEqual(peak_second_speaker(scores, 0, 16_000, 192_000, 10), 0.62)

    def test_quiet_voice_respects_the_full_context_peak_and_maximum_gain(self):
        detector, native, model = Mock(), Mock(), Mock()
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "quiet.wav")
            for context_peak, probe_level in ((10000, 50), (0, 20)):
                with self.subTest(context_peak=context_peak, probe_level=probe_level):
                    pcm = np.full(48001, probe_level, dtype="<i2")
                    pcm[0] = context_peak
                    write_pcm_wav(path, pcm)
                    with self.assertRaisesRegex(SampleRejected, "voice_sample_quiet"):
                        extract_voiceprint(model, path, detector, (1, pcm.size), native)
        detector.inspect_probe.assert_not_called()
        native.activity.assert_not_called()
        model.inference.assert_not_called()

    def test_inference_receives_only_the_probed_pcm(self):
        candidate = np.full(48000, 250, dtype="<i2")
        context = np.concatenate((np.full(8000, 32767, dtype="<i2"), candidate, np.zeros(4000, dtype="<i2")))
        probe = (8000, 56000)

        def infer(path, **kwargs):
            with wave.open(path, "rb") as audio:
                self.assertEqual(audio.getnframes(), candidate.size)
                self.assertEqual(audio.readframes(candidate.size), candidate.tobytes())
            return [{"spk_embedding": torch.ones(192)}]

        model = Mock(spk_kwargs={})
        model.inference.side_effect = infer
        detector = Mock()
        centers = 8000 + np.arange(160) * FRAME_SHIFT_SAMPLES
        windows = [(centers, np.ones(centers.size))]
        detector.inspect_probe.return_value = (windows, False, 0)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "context.wav")
            with wave.open(path, "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(context.tobytes())
            measured = extract_voiceprint(model, path, detector, probe)
            self.assertEqual(measured["voiced_ms"], 3000)
            self.assertEqual(measured["quality_version"], GUARDED_QUALITY_VERSION)
            checked_context, *bounds = detector.inspect_probe.call_args.args
            np.testing.assert_array_equal(checked_context, context)
            self.assertEqual(tuple(bounds), probe)
            detector.inspect_probe.return_value = (windows, False, 12)
            with self.assertRaisesRegex(SampleRejected, "voice_sample_speaker_turn"):
                extract_voiceprint(model, path, detector, probe)
            detector.inspect_probe.return_value = (windows, True, 12)
            with self.assertRaisesRegex(SampleRejected, "voice_sample_overlap"):
                extract_voiceprint(model, path, detector, probe)
            model.inference.assert_called_once()
            with self.assertRaises(InvalidVoiceProbe):
                extract_voiceprint(model, path, detector, (8000, context.size + 1))

    def test_rejects_loud_audio_without_enough_detected_speech(self):
        pcm = np.full(48000, 400, dtype="<i2")
        centers = 500 + np.arange(175) * FRAME_SHIFT_SAMPLES
        model = Mock()
        detector = Mock()
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "loud.wav")
            with wave.open(path, "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(pcm.tobytes())
            for voiced_frames in (0, 100):
                with self.subTest(voiced_frames=voiced_frames):
                    labels = np.repeat([1, 0], [voiced_frames, centers.size - voiced_frames])
                    detector.inspect_probe.return_value = ([(centers, labels)], False, 0)
                    with self.assertRaisesRegex(SampleRejected, "voice_sample_quiet"):
                        extract_voiceprint(model, path, detector)
        model.inference.assert_not_called()

    def test_native_confirmation_checks_loud_candidates_for_overlap_and_turns(self):
        pcm = np.full(64000, 400, dtype="<i2")
        centers = 8000 + np.arange(170) * FRAME_SHIFT_SAMPLES
        detector = Mock()
        detector.inspect_probe.return_value = ([(centers, np.ones(centers.size))], False, 0)
        native = Mock(configuration="native-guard-fixture")
        native.voice_probe_scores.return_value = (0.25, 0.0, 0.0)
        model = Mock(spk_kwargs={})
        model.inference.return_value = [{"spk_embedding": torch.ones(192)}]
        probe = (8000, 56000)

        def tracks(intervals):
            return [dict(speaker=speaker, start_ms=start, end_ms=end) for speaker, start, end in intervals]

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "loud.wav")
            write_pcm_wav(path, pcm)
            for intervals in (
                [("a", 500, 3500), ("b", 0, 500), ("b", 3500, 4000)],
                [("a", 500, 3500), ("b", 1000, 1199), ("b", 1450, 1600)],
            ):
                native.activity.return_value = tracks(intervals)
                sampled = extract_voiceprint(model, path, detector, probe, native)
                self.assertFalse(sampled["low_level"])
            for intervals, expected in (
                ([("a", 500, 3500), ("b", 700, 800), ("c", 800, 900)], "voice_sample_overlap"),
                ([("a", 500, 1500), ("b", 1650, 1850)], "voice_sample_speaker_turn"),
                ([("a", 500, 1500), ("b", 1650, 1850), ("b", 1900, 2100), ("c", 1900, 2150)],
                 "voice_sample_overlap"),
            ):
                with self.subTest(expected=expected):
                    native.activity.return_value = tracks(intervals)
                    with self.assertRaisesRegex(SampleRejected, expected):
                        extract_voiceprint(model, path, detector, probe, native)
            native.activity.assert_called_with(path, 4000)
        self.assertEqual(model.inference.call_count, 2)
