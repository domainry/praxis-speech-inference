from io import BytesIO
import unittest
import wave

import numpy as np

from evaluate_capture_reference import capture_alignment, score_shared_interval


def wav(samples):
    data = BytesIO()
    with wave.open(data, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(samples.astype("<i2").tobytes())
    data.seek(0)
    return wave.open(data, "rb")


class CaptureReferenceTest(unittest.TestCase):
    def test_source_prefix_has_zero_offset(self):
        source = np.arange(32_000)
        with wav(source) as original, wav(source[:31_000]) as captured:
            self.assertEqual(capture_alignment(original, captured),
                             {"method": "exact_pcm_prefix", "captured_minus_source_ms": 0})

    def test_browser_gain_and_padding_do_not_change_capture_alignment(self):
        rng = np.random.default_rng(7)
        source = np.repeat(rng.integers(1500, 15_000, 4500), 160)
        captured = np.concatenate((np.zeros(1600), source * .6))
        with wav(source) as original, wav(captured) as recorded:
            result = capture_alignment(original, recorded)
        self.assertEqual(result["method"], "energy_envelope")
        self.assertEqual(result["captured_minus_source_ms"], 100)
        with wav(source) as original, wav(np.zeros_like(source)) as silent:
            with self.assertRaisesRegex(ValueError, "对齐证据"):
                capture_alignment(original, silent)

    def test_partial_text_at_recorder_cut_is_excluded_from_both_sides(self):
        reference = [{"start_ms": 50, "end_ms": 500, "text": "第一句", "speaker": "a"},
                     {"start_ms": 600, "end_ms": 850, "text": "这里还没说完", "speaker": "b"}]
        hypothesis = [dict(reference[0], speaker="0"),
                      {"start_ms": 580, "end_ms": 800, "text": "这里", "speaker": "1"}]
        result = score_shared_interval(reference, hypothesis, 0, 800)
        self.assertEqual(result["scored_source_ms"], [0, 580])
        self.assertEqual(result["model_utterances"], 1)
        self.assertEqual(result["character_error_rate"], 0)
        self.assertEqual(result["diarization_error_rate"], 0)
