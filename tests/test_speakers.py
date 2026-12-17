import unittest
from unittest.mock import Mock

import numpy as np
import torch

from speakers import cluster_short_recordings, cluster_spectral_embeddings, merge_speaker_fragments


class SpeakerFragmentTest(unittest.TestCase):
    def test_spectral_assignments_are_independent_of_global_random_state(self):
        features = np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1], [2, 2]], dtype=float)
        previous_state = np.random.get_state()
        try:
            first = None
            for seed in (0, 1, 2):
                np.random.seed(seed)
                expected_next = np.random.RandomState(seed).random_sample()
                labels = cluster_spectral_embeddings(features, 3)
                self.assertEqual(np.random.random_sample(), expected_next)
                self.assertEqual(len(np.unique(labels)), 3)
                if first is None:
                    first = labels
                else:
                    np.testing.assert_array_equal(labels, first)
        finally:
            np.random.set_state(previous_state)

    def test_merges_supported_fragments_and_preserves_the_other_speaker(self):
        labels = np.array([0, 0, 1, 1, 2, 2])
        features = np.array([[1, 0], [1, 0], [0.6, 0.8], [0.6, 0.8], [0, -1], [0, -1]])
        actual = merge_speaker_fragments(labels, features)

        self.assertEqual(actual[0], actual[2])
        self.assertNotEqual(actual[0], actual[4])
        np.testing.assert_array_equal(labels, [0, 0, 1, 1, 2, 2])

    def test_neither_a_single_matching_pair_nor_a_chain_can_merge_different_speakers(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        features = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]])
        np.testing.assert_array_equal(merge_speaker_fragments(labels, features), labels)

        angles = np.radians([0, 48, 105])
        labels = np.array([0, 1, 2])
        actual = merge_speaker_fragments(labels, np.column_stack((np.cos(angles), np.sin(angles))))
        self.assertEqual(actual[0], actual[1])
        self.assertNotEqual(actual[1], actual[2])

    def test_explicit_speaker_count_and_independent_diarization_keep_their_labels(self):
        upstream = Mock()
        labels = np.array([0, 0, 1, 1])
        upstream.spectral_cluster.return_value = labels
        upstream.merge_by_cos.return_value = labels
        upstream.model_config = {"merge_thr": 0.78}
        voice = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.6, 0.8], [0.6, 0.8]])

        self.assertEqual(set(cluster_short_recordings(upstream)(voice)), {0})
        np.testing.assert_array_equal(cluster_short_recordings(upstream)(voice, oracle_num=2), labels)
        native = cluster_short_recordings(upstream, merge_fragments=False)
        np.testing.assert_array_equal(native(voice), labels)
        self.assertEqual(set(native(voice, merge_fragments=True)), {0})
        np.testing.assert_array_equal(native(voice), labels)
