from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import wave

import numpy as np

from speech_confirmation import SpeechActivity, SpeechConfirmation, with_onset_check


class SpeechConfirmationTest(unittest.TestCase):
    def setUp(self):
        self.options = SimpleNamespace(lookback_time_start_point=200, max_end_silence_time=800,
                                       sil_to_speech_time_thres=150, max_single_segment_time=60_000)
        self.frames = np.arange(144, 4241, 32)
        self.activity = SpeechActivity(self.frames, self.frames[5:15])

    def test_confirmed_onset_precedes_first_decoded_region_without_changing_audio(self):
        rows = [{"key": "a", "value": [[3360, 6150]]}]
        vad = Mock(vad_opts=self.options)
        vad.inference.return_value = rows, {"time": 1}
        model = SimpleNamespace(vad_model=vad, spk_model=object())
        request = with_onset_check(model, self.activity)
        result, metadata = request.vad_model.inference(data_in=["sample.wav"])
        vad.inference.assert_called_once_with(data_in=["sample.wav"])
        self.assertEqual(result, [{"key": "a", "value": [[0, 6150]]}])
        self.assertEqual(metadata, {"time": 1})
        self.assertEqual(rows[0]["value"], [[3360, 6150]])
        self.assertIs(request.spk_model, model.spk_model)
        self.assertIs(model.vad_model, vad)

    def test_pause_tolerates_only_an_isolated_weak_pulse_between_full_silences(self):
        def silent(weak, strong=()):
            activity = SpeechActivity(np.asarray(weak), np.asarray(strong))
            return activity.is_silent_pause(self.options, 0, 3000)

        self.assertTrue(silent([]))
        self.assertTrue(silent([1200, 1232]))
        self.assertFalse(silent([1200, 1232], [1232]))
        self.assertFalse(silent(np.arange(1200, 1360, 32)))
        self.assertFalse(silent([1200, 1808]))
        self.assertFalse(silent([1040]))
        self.assertFalse(silent([1968]))
        self.options.sil_to_speech_time_thres = 64
        self.assertFalse(silent([1200, 1232]))

    def test_noise_short_prefix_and_silence_cannot_add_an_utterance(self):
        intervals = [[3360, 6150]]
        for activity in (SpeechActivity(self.frames, self.frames[:4]),
                         SpeechActivity(self.frames, self.frames[-10:]),
                         SpeechActivity(self.frames[90:], self.frames[90:]),
                         SpeechActivity(self.frames[:-55], self.frames[:25]),
                         SpeechActivity(self.frames[self.frames != 3344], self.frames[:25])):
            self.assertEqual(activity.recover_starts(intervals, self.options), intervals)
        self.assertEqual(self.activity.recover_starts([], self.options), [])

    def test_never_cross_previous_segment_or_exceed_the_detector_limit(self):
        intervals = [[0, 1800], [3360, 6150]]
        activity = SpeechActivity(self.frames, self.frames)
        self.assertEqual(activity.recover_starts(intervals, self.options), [[0, 1800], [1800, 6150]])
        self.assertEqual(self.activity.recover_starts(intervals, self.options), intervals)
        self.options.max_single_segment_time = 4200
        self.assertEqual(activity.recover_starts(intervals, self.options), intervals)

    def test_one_pass_reads_speech_and_strong_frames_on_the_original_time_axis(self):
        confirmation = SpeechConfirmation.__new__(SpeechConfirmation)
        confirmation.session = Mock()
        # 25 continuous 32 ms frames precede the cut. Five provide 160 ms of
        # stronger evidence. The partial final frame should only run once.
        probabilities = [0.01] * 10 + [0.50] * 5 + [0.10] * 21
        confirmation.session.run.side_effect = [(np.array([p]), None) for p in probabilities]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "voice.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(bytes(512 * 2 * len(probabilities) - 2))
            activity = confirmation.activity(path)
        self.assertEqual(confirmation.session.run.call_count, len(probabilities))
        np.testing.assert_array_equal(activity.strong_ms, [336, 368, 400, 432, 464])
        self.assertEqual(activity.recover_starts([[1120, 1150]], self.options), [[120, 1150]])
        self.assertEqual(activity.recover_starts([[1119, 1150]], self.options), [[1119, 1150]])
