import unittest
from copy import deepcopy
from io import BytesIO
import wave

import numpy as np

from evaluate_overlapping_transcription import render_retry_audio, retry_windows, supplement


def segment(start, end, speaker, text):
    return {"start_ms": start, "end_ms": end, "speaker": speaker, "text": text}


class OverlappingTranscriptionTest(unittest.TestCase):
    def test_adds_only_independently_supported_second_speech(self):
        primary = segment(100, 2100, "original", "我们先确认时间")
        baseline = [primary]
        snapshot = deepcopy(baseline)
        anchor = segment(100, 2050, "track-a", primary["text"])
        distinct = segment(800, 1700, "track-b", "三点半可以")
        duplicate = segment(800, 1700, "track-b", primary["text"])
        silence = segment(1800, 2600, "track-b", "另外再确认")
        streams = [[anchor], [distinct, duplicate, silence]]
        self.assertEqual(supplement(baseline, streams, []), [])
        self.assertEqual(supplement(baseline, streams, [(700, 1800)]), [dict(distinct, speaker="overlap-2")])
        self.assertEqual(supplement(baseline, [[dict(anchor, text="项目预算清单")], [distinct]], [(700, 1800)]), [])
        self.assertEqual(baseline, snapshot)

    def test_retry_uses_original_anchors_and_does_not_repeat_a_phrase_cropped_out_of_the_baseline(self):
        primary = segment(100, 2600, "original", "我们先确认会议时间和参会人员")
        anchor = dict(primary, speaker="track-a")
        excerpt = segment(1000, 1700, "track-b", "确认会议时间")
        second = dict(excerpt, text="三点半可以")
        baseline, tracks = [primary], [[anchor], []]
        overlap = [(900, 1800)]
        self.assertEqual(supplement(baseline, tracks, overlap, retry=[[], [excerpt]]), [])
        self.assertEqual(supplement(baseline, tracks, overlap, retry=[[], [second]]), [dict(second, speaker="overlap-2")])
        self.assertEqual(baseline, [primary])

    def test_retry_keeps_timing_and_does_not_clip_a_quiet_stem(self):
        self.assertEqual(retry_windows([(20, 180), (180, 400), (1300, 1550), (4800, 4900)], 5000), [(0, 2050)])
        original = np.full(16_000, 256, dtype="<i2")
        wav, gain = render_retry_audio(original, 100, 250, True)
        with wave.open(BytesIO(wav), "rb") as stream:
            self.assertEqual(stream.getparams()[:4], (1, 2, 16_000, 2400))
            samples = np.frombuffer(stream.readframes(2400), dtype="<i2")
        self.assertAlmostEqual(gain, 10 ** (12 / 20))
        self.assertTrue(np.all(samples == round(256 * gain)))
        self.assertTrue(np.all(original == 256))
