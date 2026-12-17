from functools import partial

import numpy as np
from scipy.cluster.hierarchy import complete, fcluster
from sklearn.cluster import k_means


DEFAULT_CLUSTERING = "funasr-spectral-pairwise-v3"
MIN_MEDIAN_SIMILARITY = 0.50
# FunASR switches from spectral clustering to HDBSCAN at this size.
SPECTRAL_WINDOW_LIMIT = 2048


def cluster_spectral_embeddings(embeddings, speaker_count):
    # Fixed local initialization keeps the same recording independent of earlier requests.
    _, labels, _ = k_means(embeddings, speaker_count, n_init=10, random_state=0)
    return labels


def merge_speaker_fragments(labels, features):
    clusters, memberships = np.unique(labels, return_inverse=True)
    if len(clusters) < 2:
        return labels

    vectors = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    groups = [vectors[memberships == index] for index in range(len(clusters))]
    distances = []
    for index, first in enumerate(groups):
        for second in groups[index + 1:]:
            similarity = np.median(first @ second.T)
            distances.append(1.0 - np.clip(similarity, -1.0, 1.0))

    # Complete linkage requires agreement for every original cluster pair.
    # One cluster cannot bridge two clusters that disagree with each other.
    merged = fcluster(complete(distances), t=1.0 - MIN_MEDIAN_SIMILARITY, criterion="distance")
    return labels if len(np.unique(merged)) == len(clusters) else merged[memberships] - 1


def cluster_short_recordings(upstream, *, merge_fragments=True):
    def cluster(embeddings, *, oracle_num=None, merge_fragments):
        windows = embeddings.shape[0]
        features = embeddings.detach().cpu().numpy()
        if 3 <= windows < 20:
            # FunASR 1.4.29 returns one label below 20 windows. Its spectral
            # implementation can estimate speaker count in this range already.
            expected = None if oracle_num is None else min(oracle_num, windows)
            labels = upstream.spectral_cluster(features, expected)
            if expected is None:
                labels = upstream.merge_by_cos(labels, features, upstream.model_config["merge_thr"])
        else:
            labels = upstream(embeddings, oracle_num=oracle_num)
        if merge_fragments and oracle_num is None and 3 <= windows < SPECTRAL_WINDOW_LIMIT:
            labels = merge_speaker_fragments(labels, features)
        return labels

    return partial(cluster, merge_fragments=merge_fragments)
