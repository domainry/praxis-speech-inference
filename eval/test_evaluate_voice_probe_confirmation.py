import unittest

import numpy as np

from evaluate_voice_gallery import rank
from evaluate_voice_probe_confirmation import combine_probes, paired_decision
from voice_match import VOICE_DIMENSIONS


class PairedProbeTest(unittest.TestCase):
    def test_raw_mean_uses_the_same_enrollment_for_both_probes(self):
        first, second = np.eye(2, VOICE_DIMENSIONS)
        vectors = {"first": first.tolist(), "second": second.tolist(), "opposite": (-first).tolist()}
        gallery = {"same-person": ("first", "second"), "other": ("second", "opposite")}
        mean, normalized, agreement = combine_probes(first, second)
        self.assertEqual(agreement, 0)
        first_score = dict(rank(vectors, gallery, first)["maximum_of_two"])["same-person"]
        second_score = dict(rank(vectors, gallery, second)["maximum_of_two"])["same-person"]
        fixed_score = dict(rank(vectors, gallery, mean)["maximum_of_two"])["same-person"]
        normalized_score = dict(rank(vectors, gallery, normalized)["maximum_of_two"])["same-person"]
        self.assertEqual((first_score + second_score) / 2, 1)
        self.assertEqual(fixed_score, 0.5)
        self.assertAlmostEqual(normalized_score, np.sqrt(0.5))

    def test_pair_cannot_promote_a_below_threshold_primary_or_a_different_leader(self):
        primary = {"leader": "a", "candidate": True}
        self.assertTrue(paired_decision(primary, {}, False)["candidate"])
        self.assertFalse(paired_decision(primary, {"leader": "b", "candidate": True}, True)["candidate"])
        self.assertFalse(paired_decision(primary, {"leader": "a", "candidate": False}, True)["candidate"])
        self.assertTrue(paired_decision(primary, primary, True)["candidate"])
        self.assertFalse(paired_decision(dict(primary, candidate=False), primary, True)["candidate"])
