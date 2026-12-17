import unittest

import numpy as np

from evaluate_voice_reference_review import compare_reference
from replay_voice_reference_review import compare_trials
from voice_match import VOICE_DIMENSIONS, cosine_scores


class RecordingReviewTest(unittest.TestCase):
    def setUp(self):
        first, second, channel = np.eye(3, VOICE_DIMENSIONS)
        self.probe = (first - 2 * channel) / np.sqrt(5)
        self.enrollments = [(first + channel) / np.sqrt(2), (first + 2 * channel) / np.sqrt(5),
                            (second - channel) / np.sqrt(2), (second + channel) / np.sqrt(2)]
        self.groups = [0, 0, 1, 1]
        self.payload = dict(version=1, probe=self.probe.tolist(), references=np.asarray(self.enrollments).tolist())

    def test_projection_removes_shared_source_difference_without_modifying_raw_scores(self):
        first, second, channel = np.eye(3, VOICE_DIMENSIONS)
        refs = [(speaker + multiplier * channel) / np.sqrt(5)
                for speaker in (first, second) for multiplier in (-2, 2)]
        body = dict(self.payload, references=np.asarray(refs).tolist())
        original = cosine_scores(body)
        reviewed = cosine_scores(dict(body, reference_groups=self.groups))
        self.assertNotIn("review_scores", original)
        self.assertEqual(reviewed["scores"], original["scores"])
        np.testing.assert_allclose(reviewed["review_scores"], [1., 1., 0., 0.], atol=1e-12)
        # A probe entirely on the discarded axis has no usable residual.
        self.assertNotIn("review_scores", cosine_scores(dict(body, probe=channel.tolist(), reference_groups=self.groups)))

    def test_reordering_references_or_renaming_groups_does_not_change_the_scores(self):
        first = cosine_scores(dict(self.payload, reference_groups=self.groups))
        order = [2, 0, 3, 1]
        shuffled = cosine_scores(dict(self.payload, references=[self.payload["references"][i] for i in order],
                                      reference_groups=[3, 2, 3, 2]))
        for key in ("scores", "review_scores"):
            np.testing.assert_allclose(shuffled[key], [first[key][i] for i in order], atol=1e-12)

    def test_incomplete_or_indistinguishable_source_variation_keeps_raw_cosines(self):
        for groups in ([0, 0, 1, 2], [0, 0, 0, 0]):
            self.assertNotIn("review_scores", cosine_scores(dict(self.payload, reference_groups=groups)))
        repeated = [self.payload["references"][0]] * 2 + self.payload["references"][2:]
        self.assertNotIn("review_scores", cosine_scores(dict(self.payload, references=repeated, reference_groups=self.groups)))
        orthogonal = np.eye(4, VOICE_DIMENSIONS).tolist()
        self.assertNotIn("review_scores", cosine_scores(dict(self.payload, references=orthogonal, reference_groups=self.groups)))

    def test_groups_are_only_bounded_integers_per_reference(self):
        for bad in (None, [0, 0, 1], [1, 0, 0, True], [0, 1, 4, 1], ["id"] * 4, [-1] * 4):
            with self.subTest(groups=bad), self.assertRaises(ValueError):
                cosine_scores(dict(self.payload, reference_groups=bad))

    def test_visit_replay_requires_two_independent_sources_for_a_changed_reference(self):
        from unittest.mock import patch

        gallery = {"A": ["a1", "a2"], "B": ["b1", "b2"]}
        vectors = {name: self.probe.tolist() for name in ("a1", "a2", "b1", "b2", "probe")}
        scores = dict(scores=[.61, .2, .6, .28], review_scores=[.44, .31, .47, .46])
        with patch("evaluate_voice_reference_review.cosine_scores", return_value=scores):
            reviewed = compare_reference(gallery, vectors, "probe")
            self.assertEqual(reviewed["reference"], "B")
            self.assertTrue(reviewed["changed"])
            scores["review_scores"][-1] = .44
            self.assertFalse(compare_reference(gallery, vectors, "probe")["changed"])
            with self.assertRaisesRegex(ValueError, "distinct"):
                compare_reference(gallery, vectors, "a2")

    def test_frozen_replay_keeps_misses_and_unknowns_separate_and_checks_original(self):
        from unittest.mock import patch

        policy = "two_pc"
        baseline = {policy: {"leader": "A", "score": .61}}
        trials = [
            dict(probe="a", speaker="A", known=True, results=baseline),
            dict(probe="b", speaker="B", known=True, results=baseline),
            dict(probe="c", speaker="C", known=False, results=baseline),
            dict(probe=None, speaker="B", known=True),
            dict(probe=None, speaker="C", known=False),
        ]
        view = dict(gallery={policy: {"A": ["a1", "a2"], "B": ["b1", "b2"]}},
                    trials=trials, omitted_trials_no_initial_enrollment={"D": 3})
        vectors = {name: self.probe.tolist() for name in ("a1", "a2", "b1", "b2", "a", "b", "c")}
        scores = dict(scores=[.61, .2, .6, .28], review_scores=[.44, .31, .47, .46])
        with patch("evaluate_voice_reference_review.cosine_scores", return_value=scores):
            report = compare_trials(view, policy, vectors)
            self.assertEqual(report["totals"], dict(known=2, unknown=1, original_correct=1, reviewed_correct=1,
                                                     lost_correct=1, unknown_reference_changes=1, no_enrollment=3,
                                                     known_quality_rejected=1, unknown_quality_rejected=1))
            self.assertEqual([row["sample"] for row in report["changes"]], ["a", "b", "c"])
            baseline[policy]["score"] = .59
            with self.assertRaisesRegex(ValueError, "Original reference changed"):
                compare_trials(view, policy, vectors)
