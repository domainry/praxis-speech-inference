import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import evaluate_short_turns as evaluation


GRID = '''    item [1]:
        name = "first"
        intervals: size = 3
        intervals [1]:
            xmin = 0
            xmax = 0.0025
            text = ""
        intervals [2]:
            xmin = 0.0025
            xmax = 90.50
            text = "甲""乙"
        intervals [3]:
            xmin = 90.50
            xmax = 120
            text = "丙"
'''


class OpeningDiagnosticTest(unittest.TestCase):
    def test_grid_rounds_half_up_and_clips_last_interval(self):
        self.assertEqual(evaluation.reference_turns(GRID), [
            dict(start_ms=3, end_ms=90000, speaker="first", text='甲"乙'),
        ])
        with self.assertRaises(ValueError):
            evaluation.reference_turns(GRID.replace("size = 3", "size = 4"))

    def test_same_first_channel_is_sent_to_preview_and_final(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(evaluation, "DURATION_MS", 100):
            wav, grid = Path(folder) / "test.wav", Path(folder) / "test.TextGrid"
            grid.write_text(GRID)
            pcm = np.arange(4000, dtype=np.int16).reshape(2000, 2)
            sf.write(wav, pcm, 16000)
            result = dict(parameters=dict(components={}, speaker_clustering="test"), processing_ms=1,
                          segments=[dict(start_ms=3, end_ms=100, speaker_local_id="0", text="甲乙")])
            with patch.object(evaluation, "request", return_value=result) as request:
                report = evaluation.compare(wav, grid)
            first, second = request.call_args_list
            self.assertEqual((first.kwargs, second.kwargs), ({"final": False}, {"final": True}))
            self.assertEqual(first.args, second.args)
            samples, rate = sf.read(io.BytesIO(first.args[0]), dtype="int16")
            self.assertEqual(rate, 16000)
            np.testing.assert_array_equal(samples, pcm[:1600, 0])
            self.assertEqual(report["final"]["der"], 0)
            self.assertEqual(report["final"]["cer"], 0)
            self.assertFalse(report["changed"])
