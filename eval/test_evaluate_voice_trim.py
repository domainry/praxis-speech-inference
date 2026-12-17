import unittest

from evaluate_voice_trim import expected_reference, reference_outcome


def speech(start, end, speaker):
    return {"start_ms": start, "end_ms": end, "speaker": speaker}


class VoiceTrimEvaluationTest(unittest.TestCase):
    def test_clean_wrong_speaker_is_visible_in_the_report(self):
        transcript = [speech(0, 3000, "a"), speech(4000, 6500, "a")]
        reference = [speech(0, 3000, "other"), speech(4000, 6500, "target")]
        parent = speech(0, 3000, "a")
        result = dict(speech(400, 2800, "a"), reference="solo")
        self.assertEqual(reference_outcome(result, {"transcript": transcript}, {"segments": reference}, "a", parent),
                         "solo_wrong")

    def test_sample_cannot_prove_its_own_label(self):
        parent = speech(0, 3000, "a")
        self.assertIsNone(expected_reference([parent], [speech(0, 3000, "target")], "a", parent))

    def test_overlapping_reference_outside_the_probe_does_not_supply_identity(self):
        parent = speech(0, 3000, "a")
        transcript = [parent, speech(4000, 6500, "a")]
        reference = [speech(4000, 6500, "target"), speech(4200, 6400, "other")]
        self.assertIsNone(expected_reference(transcript, reference, "a", parent))
