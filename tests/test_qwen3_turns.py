import unittest

from qwen3_asr_engine import exclusive_speaker_turns, vad_frames_to_turns


class Qwen3TurnsTest(unittest.TestCase):
    def test_exclusive_speaker_turns_resolves_overlaps_and_drops_buried_interjections(self):
        tracks = [
            {"start_ms": 261, "end_ms": 4449, "speaker": "1"},
            {"start_ms": 1081, "end_ms": 1919, "speaker": "2"},  # buried <1.5s inside spk 1 -> drop
            {"start_ms": 16691, "end_ms": 25679, "speaker": "1"},
            {"start_ms": 24421, "end_ms": 27959, "speaker": "3"},  # overlaps tail of spk 1 -> split at 24421
            {"start_ms": 28100, "end_ms": 34089, "speaker": "3"},  # gap 141ms same spk -> merge with prev
        ]
        turns = exclusive_speaker_turns(tracks, 46848)
        self.assertEqual(len(turns), 3)
        self.assertEqual((turns[0]["start_ms"], turns[0]["end_ms"], turns[0]["speaker_local_id"]), (261, 4449, "0"))
        self.assertEqual((turns[1]["start_ms"], turns[1]["end_ms"], turns[1]["speaker_local_id"]), (16691, 24421, "0"))
        self.assertEqual((turns[2]["start_ms"], turns[2]["end_ms"], turns[2]["speaker_local_id"]), (24421, 34089, "1"))

    def test_vad_frames_to_turns_groups_voiced_frames(self):
        frames = [100, 132, 164, 500, 2000, 2032, 2400]
        turns = vad_frames_to_turns(frames, 5000)
        self.assertEqual(len(turns), 2)
        self.assertEqual((turns[0]["start_ms"], turns[0]["end_ms"]), (100, 532))
        self.assertEqual((turns[1]["start_ms"], turns[1]["end_ms"]), (2000, 2432))


if __name__ == "__main__":
    unittest.main()
