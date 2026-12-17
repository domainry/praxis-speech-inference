import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from native_diarization import SpeakerDiarizationError
from server import transcribe
from speakers import DEFAULT_CLUSTERING
from speech_confirmation import SpeechActivity


def track(speaker, start, end):
    return {"speaker": speaker, "start_ms": start, "end_ms": end}


class ShortTurnReviewTest(unittest.TestCase):
    def setUp(self):
        self.sentence = {
            "start": 50, "end": 3450, "spk": 0, "text": "甲乙 A 丁。",
            "raw_text": "甲 乙 a 丁", "confidence": .85,
            "timestamp": [[50, 300], [300, 600], [1400, 2000], [2200, 3450]],
        }
        self.model = Mock()
        self.model.vad_model.vad_opts.max_end_silence_time = 800
        self.model.generate.return_value = [{"sentence_info": [self.sentence]}]
        self.confirmation = Mock()
        speech = np.array([60, 500, 1600, 2400, 3100, 3460])
        self.confirmation.activity.return_value = SpeechActivity(speech, np.array([]))
        self.diarizer = SimpleNamespace(
            mode="recording", short_turn_configuration="short-review",
            activity=Mock(return_value=[
                track("main", 0, 660), track("other", 1350, 2050), track("main", 2150, 3500),
            ]),
        )

    def run_asr(self, duration=3500):
        with patch("server.wav_duration", return_value=3500):
            return transcribe(self.model, "fixture.wav", self.diarizer, recording_ms=duration,
                              speech_confirmation=self.confirmation)

    def assert_unchanged(self, result):
        self.assertEqual(result["parameters"]["speaker_clustering"], DEFAULT_CLUSTERING)
        self.assertEqual(result["segments"], [
            {"start_ms": 50, "end_ms": 3450, "text": "甲乙 A 丁。", "speaker_local_id": "0", "confidence": .85},
        ])

    def test_returns_to_original_speaker_and_preserves_token_case_and_confidence(self):
        result = self.run_asr(3501)
        self.diarizer.activity.assert_called_once_with("fixture.wav", 3500)
        self.assertEqual(result["parameters"]["speaker_clustering"], "short-review")
        self.assertEqual(result["segments"], [
            {"start_ms": 50, "end_ms": 600, "text": "甲乙", "speaker_local_id": "0", "confidence": .85},
            {"start_ms": 1400, "end_ms": 2000, "text": "A", "speaker_local_id": "1", "confidence": .85},
            {"start_ms": 2200, "end_ms": 3450, "text": "丁。", "speaker_local_id": "0", "confidence": .85},
        ])
        self.assertTrue(self.model.generate.call_args.kwargs["return_raw_text"])

    def test_untranscribed_activity_never_receives_a_neighbouring_word(self):
        self.diarizer.activity.return_value.insert(1, track("missing", 700, 1250))
        result = self.run_asr()
        self.assertEqual([r["text"] for r in result["segments"]], ["甲乙", "A", "丁。"])
        self.assertEqual([r["speaker_local_id"] for r in result["segments"]], ["0", "1", "0"])

    def test_clips_must_agree_before_a_missing_turn_is_inserted(self):
        self.diarizer.activity.return_value.insert(1, track("third", 640, 1360))
        strong = np.array([60, 160, 450, 980, 1600, 2400, 3100])
        self.confirmation.activity.return_value = SpeechActivity(strong, strong)
        pcm = np.arange(3500 * 16, dtype="<i2")
        decoded = []

        def decode(input, **options):
            if input == original.name:
                return [{"sentence_info": [self.sentence]}]
            with wave.open(input, "rb") as clip:
                samples = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2")
            start = int(samples[0]) // 16
            self.assertTrue(np.array_equal(samples, pcm[start * 16:start * 16 + len(samples)]))
            decoded.append((start, len(samples) // 16, input))
            return [{"sentence_info": [{"start": 80, "end": 540, "text": "丙方。", "spk": 0}]}]

        self.model.generate.side_effect = decode
        with tempfile.NamedTemporaryFile(suffix=".wav") as original:
            with wave.open(original.name, "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                out.writeframes(pcm.tobytes())
            result = transcribe(self.model, original.name, self.diarizer, recording_ms=3500,
                                speech_confirmation=self.confirmation)
        self.assertEqual([(start, duration) for start, duration, _ in decoded], [(660, 690), (640, 720)])
        self.assertFalse(any(Path(path).exists() for _, _, path in decoded))
        self.assertEqual([r["text"] for r in result["segments"]], ["甲乙", "丙方。", "A", "丁。"])
        self.assertEqual([r["speaker_local_id"] for r in result["segments"]], ["0", "1", "2", "0"])
        missing = result["segments"][1]
        self.assertEqual((missing["start_ms"], missing["end_ms"]), (740, 1200))

    def test_uncorroborated_gap_does_not_add_text(self):
        self.diarizer.activity.return_value.insert(1, track("third", 640, 1360))
        first = {"start_ms": 670, "end_ms": 980, "text": "丙方"}
        for responses in [
            [None], [dict(first, text="甲乙")], [dict(first, text="呃")],
            [first, None], [first, dict(first, text="别人")],
            [first, dict(first, start_ms=990, end_ms=1300)],
        ]:
            with self.subTest(responses=responses), patch("server._decode_clip", side_effect=responses) as decode:
                self.assertEqual([r["text"] for r in self.run_asr()["segments"]], ["甲乙", "A", "丁。"])
                self.assertEqual(decode.call_count, len(responses))

    def test_other_asr_text_in_gap_blocks_extra_decoding(self):
        self.diarizer.activity.return_value.insert(1, track("third", 640, 1360))
        strong = np.array([60, 980, 1600, 2400, 3100])
        self.confirmation.activity.return_value = SpeechActivity(strong, strong)
        self.model.generate.return_value[0]["sentence_info"].append(
            {"start": 950, "end": 1230, "text": "丙方", "spk": 0})
        with patch("server._decode_clip") as decode:
            self.assertEqual([r["text"] for r in self.run_asr()["segments"]], ["甲乙", "丙方", "A", "丁。"])
            decode.assert_not_called()

    def test_turn_majority_can_resolve_words_at_an_overlapping_edge(self):
        self.diarizer.activity.return_value = [
            track("first", 0, 660), track("second", 1340, 2350), track("third", 1890, 3500),
        ]
        self.sentence.update(text="甲乙 AB 丁。", raw_text="甲 乙 a b 丁",
                             timestamp=[[50, 300], [300, 600], [1400, 1800], [1800, 2000], [2200, 3450]])
        self.assertEqual([r["text"] for r in self.run_asr()["segments"]], ["甲乙", "AB", "丁。"])

    def test_conflicting_tracks_or_half_coverage_do_not_change_the_sentence(self):
        for tracks in [
            [track("one", 0, 3500)],
            [track("a", 0, 600), track("b", 1400, 1700), track("a", 2200, 3500)],
            [track("a", 0, 600), track("b", 1400, 1800), track("c", 1800, 2000), track("a", 2200, 3500)],
            [track("a", 0, 3500), track("b", 1250, 2100)],
            [],
        ]:
            with self.subTest(tracks=tracks):
                self.diarizer.activity.return_value = tracks
                self.assert_unchanged(self.run_asr())

    def test_missing_or_corrupt_alignment_never_starts_native_inference(self):
        original = dict(self.sentence)
        for values in [
            {"raw_text": None}, {"raw_text": "甲 乙 b 丁"}, {"timestamp": []},
            {"timestamp": [[50, 300], [300, 600], [1400, 2000], [1900, 3450]]},
            {"timestamp": [[50, 300], [300, 600], [1400, 2000], [2200, 3451]]},
            {"timestamp": [[50, 300], [300, 600], [1400, 2000], [True, 3450]]},
            {"timestamp": [[50, 300], [300, 600], [1399, 2000], [2200, 3450]]},
        ]:
            self.sentence.update(original | values)
            self.assert_unchanged(self.run_asr())
        self.diarizer.activity.assert_not_called()

    def test_preview_partial_recording_and_missing_labels_skip_review(self):
        for duration in (0, 3499, 3502, 8000):
            self.assert_unchanged(self.run_asr(duration))
        self.model.generate.return_value[0]["sentence_info"].append(
            {"start": 3450, "end": 3500, "text": "嗯。"})
        self.assertEqual(len(self.run_asr()["segments"]), 2)
        self.diarizer.activity.assert_not_called()

    def test_existing_speakers_can_have_a_merged_sentence(self):
        self.model.generate.return_value[0]["sentence_info"].append(
            {"start": 3450, "end": 3500, "spk": 1, "text": "嗯。"})
        self.diarizer.activity.return_value[-1]["end_ms"] = 3450
        self.diarizer.activity.return_value.append(track("third", 3450, 3500))
        result = self.run_asr()
        self.assertEqual([r["speaker_local_id"] for r in result["segments"]], ["0", "1", "0", "2"])
        self.diarizer.activity.assert_called_once()

    def test_same_track_cannot_support_two_existing_labels_even_if_total_count_matches(self):
        self.model.generate.return_value[0]["sentence_info"].extend([
            {"start": 0, "end": 50, "spk": 1, "text": "嗯。"},
            {"start": 3450, "end": 3500, "spk": 2, "text": "好。"},
        ])
        self.diarizer.activity.return_value = [
            track("same", 0, 50), track("one", 50, 600), track("two", 1400, 2000),
            track("one", 2200, 3450), track("same", 3450, 3500),
        ]
        result = self.run_asr()
        self.assertEqual(result["parameters"]["speaker_clustering"], DEFAULT_CLUSTERING)
        self.assertEqual([r["text"] for r in result["segments"]], ["嗯。", "甲乙 A 丁。", "好。"])

    def test_native_failure_keeps_valid_transcription_without_exposing_diagnostics(self):
        self.diarizer.activity.side_effect = SpeakerDiarizationError("private-audio-path")
        with patch("server.log") as logged:
            self.assert_unchanged(self.run_asr())
            logged.assert_called_once_with("short_turn_review_unavailable", level="warning")
