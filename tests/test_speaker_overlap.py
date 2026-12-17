import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from speaker_overlap import FRAME_SHIFT_SAMPLES, SpeakerOverlapDetector, WINDOW_SAMPLES, configured_overlap_detector, second_speaker_run, speech_ranges
from speaker_tracks import simultaneous_intervals


class PlaybackOverlapTest(unittest.TestCase):
    def test_combines_adjacent_overlap_without_joining_separated_solo_turns(self):
        tracks = [
            {"start_ms": 0, "end_ms": 2000, "speaker": "1"},
            {"start_ms": 100, "end_ms": 230, "speaker": "2"},
            {"start_ms": 230, "end_ms": 390, "speaker": "3"},
            {"start_ms": 950, "end_ms": 1100, "speaker": "2"},
            {"start_ms": 1150, "end_ms": 1270, "speaker": "3"},
            {"start_ms": 2000, "end_ms": 2500, "speaker": "2"},
        ]
        self.assertEqual(simultaneous_intervals(tracks, 200), [{"start_ms": 100, "end_ms": 390}])


def speaker_scores(start_frame, end_frame):
    scores = np.zeros((1, 589, 7), dtype=np.float32)
    scores[0, start_frame:end_frame, 4] = 1
    return (log_probabilities(scores),)


def log_probabilities(scores):
    probabilities = np.exp(scores)
    return np.log(probabilities / probabilities.sum(axis=-1, keepdims=True))


class SpeakerOverlapTest(unittest.TestCase):
    def setUp(self):
        self.detector = SpeakerOverlapDetector.__new__(SpeakerOverlapDetector)
        self.detector.session = Mock()

    def test_discards_overlap_predicted_in_padding(self):
        self.detector.session.run.return_value = speaker_scores(100, 120)
        self.assertFalse(self.detector.has_overlap(np.zeros(16000, dtype=np.float32)))

    def test_scans_the_tail_of_a_long_probe(self):
        self.detector.session.run.side_effect = (speaker_scores(0, 0), speaker_scores(530, 545))
        samples = np.zeros(WINDOW_SAMPLES + 32000, dtype=np.float32)
        self.assertTrue(self.detector.has_overlap(samples))
        self.assertEqual(self.detector.session.run.call_count, 2)

    def test_ignores_an_isolated_change_of_speaker(self):
        self.detector.session.run.return_value = speaker_scores(8, 9)
        self.assertFalse(self.detector.has_overlap(np.zeros(16000, dtype=np.float32)))

    def test_counts_a_second_solo_track_separately_from_overlap(self):
        classes = np.repeat([1, 5, 3, 0, 3, 1], [28, 30, 8, 2, 5, 3])
        self.assertEqual(second_speaker_run(classes), 8)
        self.assertEqual(second_speaker_run(np.repeat([1, 5, 0], [28, 30, 8])), 0)

    def test_turn_evidence_excludes_speakers_outside_the_probe(self):
        scores = np.zeros((1, 589, 7), dtype=np.float32)
        scores[0, 4:34, 1] = 1
        scores[0, 45:150, 2] = 1
        self.detector.session.run.return_value = (log_probabilities(scores),)
        self.assertEqual(self.detector.speaker_turn_frames(np.zeros(64000), 11000, 42000), 0)
        self.assertEqual(self.detector.speaker_turn_frames(np.zeros(64000), 0, 42000), 30)

    def test_overlap_uses_only_frame_centers_inside_the_probe(self):
        pcm = np.zeros(160000)
        self.detector.session.run.return_value = speaker_scores(20, 60)
        self.assertEqual(self.detector.probe_activity(pcm, 20000, 60000), (False, 0))
        self.assertEqual(self.detector.probe_activity(pcm, 14500, 30000), (False, 0))
        self.assertEqual(self.detector.probe_activity(pcm, 13000, 60000), (True, 0))
        self.assertEqual(self.detector.session.run.call_count, 3)

    def test_detects_sustained_overlap_split_across_speaker_combinations(self):
        single = [0.01, 0.93, 0.02, 0.01, 0.01, 0.01, 0.01]
        mixed = [0.01, 0.30, 0.10, 0.01, 0.20, 0.19, 0.19]
        probabilities = np.tile(single, (1, 589, 1)).astype(np.float32)
        probabilities[:, 50:62] = mixed
        self.detector.session.run.return_value = (np.log(probabilities),)
        pcm = np.zeros(WINDOW_SAMPLES)
        self.assertEqual(self.detector.probe_activity(pcm, 0, 48000), (True, 0))
        self.assertEqual(self.detector.probe_activity(pcm, 20000, 64000), (False, 0))

        probabilities[:, 61] = single
        self.detector.session.run.return_value = (np.log(probabilities),)
        self.assertEqual(self.detector.probe_activity(pcm, 0, 48000), (False, 0))

    def test_context_overlap_checks_the_tail_of_a_long_probe(self):
        pcm = np.zeros(WINDOW_SAMPLES + 32000)
        self.detector.session.run.side_effect = (speaker_scores(0, 0), speaker_scores(530, 545))
        self.assertEqual(self.detector.probe_activity(pcm, 0, pcm.size), (True, 0))
        self.assertEqual(self.detector.session.run.call_count, 2)

    def test_speech_in_the_shared_region_is_counted_once(self):
        centers = 64000 + np.arange(80) * FRAME_SHIFT_SAMPLES
        windows = [(centers, np.ones(centers.size)), (centers, np.ones(centers.size))]
        samples = sum((ends - starts).sum() for starts, ends in speech_ranges(windows, 0, 168000))
        self.assertEqual(samples, 80 * FRAME_SHIFT_SAMPLES)

    def test_model_root_enables_overlap_detection_without_an_override(self):
        with TemporaryDirectory() as directory, patch.dict("os.environ", {"RECORDER_VOICE_OVERLAP_MODEL_FILE": ""}):
            model_dir = Path(directory)
            with patch("speaker_overlap.MODEL_DIR", model_dir), patch("speaker_overlap.SpeakerOverlapDetector") as load:
                self.assertIsNone(configured_overlap_detector())
                path = model_dir / "voice-overlap-pyannote-3.0" / "model.onnx"
                path.parent.mkdir()
                path.touch()
                self.assertIs(configured_overlap_detector(), load.return_value)
                load.assert_called_once_with(path)
                override = model_dir / "explicit.onnx"
                with patch.dict("os.environ", {"RECORDER_VOICE_OVERLAP_MODEL_FILE": str(override)}):
                    self.assertIs(configured_overlap_detector(), load.return_value)
                load.assert_called_with(override)
