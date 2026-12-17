"""SOTA speaker verification backend scoring: AS-Norm, QMF calibration, multi-model fusion, and TTA."""

from dataclasses import dataclass
import math

import numpy as np


DEFAULT_AS_NORM_TOP_K = 200
DEFAULT_STD_FLOOR = 1e-4
QMF_FEATURE_NAMES = (
    "score",
    "min_log_duration",
    "min_snr_db",
    "min_log_norm",
    "cohort_std_sum",
)


@dataclass(frozen=True)
class UtteranceQuality:
    duration_s: float
    snr_db: float
    pre_norm: float


def normalize_vector(vector):
    """Return L2-normalized float64 1D vector and its original norm."""
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("embedding must be a non-empty finite 1D vector")
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError("embedding norm is too small to normalize")
    return arr / norm, norm


def normalize_matrix(vectors):
    """Return L2-normalized float64 2D matrix (N, D)."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("vectors must be a non-empty 2D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("vectors must contain only finite values")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("vector norm is too small to normalize")
    return arr / norms


def estimate_pcm_snr_db(pcm_samples, frame_samples=320):
    """Estimate utterance SNR in dB from 16 kHz mono int16/float PCM using frame energy percentiles."""
    pcm = np.asarray(pcm_samples, dtype=np.float64).reshape(-1)
    frame_count = pcm.size // frame_samples
    if frame_count < 4:
        return 0.0
    frames = pcm[:frame_count * frame_samples].reshape(frame_count, frame_samples)
    energies = np.mean(frames ** 2, axis=1) + 1e-8
    noise_floor = float(np.percentile(energies, 15))
    speech_level = float(np.percentile(energies, 85))
    snr = 10.0 * math.log10(max(speech_level, noise_floor) / max(noise_floor, 1e-8))
    return max(-10.0, min(60.0, snr))


def _top_k_stats(similarities, top_k, std_floor):
    """Compute mean and floored std over the top-K highest values along the last axis."""
    cohort_size = similarities.shape[-1]
    k = min(top_k, cohort_size)
    if k < 2:
        raise ValueError("AS-Norm requires at least 2 cohort vectors")
    if k < cohort_size:
        top_values = np.partition(similarities, cohort_size - k, axis=-1)[..., -k:]
    else:
        top_values = similarities
    mean = np.mean(top_values, axis=-1)
    std = np.maximum(np.std(top_values, axis=-1, ddof=0), std_floor)
    return mean, std


def adaptive_s_norm_scores(probe, gallery, cohort, *, top_k=DEFAULT_AS_NORM_TOP_K, std_floor=DEFAULT_STD_FLOOR):
    """Compute Adaptive Symmetric Normalization (AS-Norm) scores for one probe against a gallery.

    s_asnorm(e, t) = 0.5 * ((s(e, t) - mu_e) / sigma_e + (s(e, t) - mu_t) / sigma_t)
    where (mu_e, sigma_e) and (mu_t, sigma_t) are computed from the top-K highest
    impostor cohort scores for enrollment e and test probe t respectively.
    """
    if type(top_k) is not int or top_k < 2:
        raise ValueError("top_k must be an integer >= 2")
    if not math.isfinite(std_floor) or std_floor <= 0:
        raise ValueError("std_floor must be positive and finite")

    probe_unit, _ = normalize_vector(probe)
    gallery_unit = normalize_matrix(gallery)
    cohort_unit = normalize_matrix(cohort)
    if gallery_unit.shape[1] != probe_unit.shape[0] or cohort_unit.shape[1] != probe_unit.shape[0]:
        raise ValueError("probe, gallery, and cohort must share the same embedding dimension")
    if cohort_unit.shape[0] < 2:
        raise ValueError("cohort must contain at least 2 vectors")

    raw = np.clip(gallery_unit @ probe_unit, -1.0, 1.0)
    probe_cohort = np.clip(cohort_unit @ probe_unit, -1.0, 1.0)
    gallery_cohort = np.clip(gallery_unit @ cohort_unit.T, -1.0, 1.0)

    mu_t, sigma_t = _top_k_stats(probe_cohort, top_k, std_floor)
    mu_e, sigma_e = _top_k_stats(gallery_cohort, top_k, std_floor)

    z_norm = (raw - mu_e) / sigma_e
    t_norm = (raw - mu_t) / sigma_t
    scores = 0.5 * (z_norm + t_norm)
    return {
        "scores": scores,
        "raw_scores": raw,
        "probe_cohort_mean": float(mu_t),
        "probe_cohort_std": float(sigma_t),
        "gallery_cohort_means": mu_e,
        "gallery_cohort_stds": sigma_e,
    }


def fuse_model_scores(model_scores, weights=None):
    """Compute weighted linear fusion of score arrays across multiple speaker models."""
    if not isinstance(model_scores, dict) or not model_scores:
        raise ValueError("model_scores must be a non-empty dict")
    names = sorted(model_scores.keys())
    arrays = {}
    length = None
    for name in names:
        arr = np.asarray(model_scores[name], dtype=np.float64).reshape(-1)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError(f"invalid scores for model {name}")
        if length is None:
            length = arr.size
        elif arr.size != length:
            raise ValueError("all model score arrays must have the same length")
        arrays[name] = arr

    if weights is None:
        normalized = {name: 1.0 / len(names) for name in names}
    else:
        if set(weights.keys()) != set(names):
            raise ValueError("weights keys must match model_scores keys")
        raw_weights = {name: float(weights[name]) for name in names}
        if any(not math.isfinite(w) or w < 0 for w in raw_weights.values()):
            raise ValueError("weights must be finite and non-negative")
        total = sum(raw_weights.values())
        if total <= 0:
            raise ValueError("sum of weights must be positive")
        normalized = {name: w / total for name, w in raw_weights.items()}

    fused = np.zeros(length, dtype=np.float64)
    for name in names:
        fused += normalized[name] * arrays[name]
    return fused


def aggregate_contact_scores(scores, contact_ids, *, mode="max", temperature=0.5):
    """Aggregate reference-level scores per contact and compute top contact and margin."""
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if arr.size == 0 or arr.size != len(contact_ids):
        raise ValueError("scores and contact_ids must have the same non-empty length")
    grouped = {}
    for score, contact in zip(arr.tolist(), contact_ids):
        grouped.setdefault(contact, []).append(score)

    by_contact = {}
    for contact, values in grouped.items():
        if mode == "max":
            by_contact[contact] = max(values)
        elif mode == "mean":
            by_contact[contact] = float(np.mean(values))
        elif mode == "logsumexp":
            if temperature <= 0:
                raise ValueError("temperature must be positive")
            scaled = np.asarray(values, dtype=np.float64) / temperature
            peak = float(np.max(scaled))
            by_contact[contact] = float(temperature * (peak + math.log(float(np.mean(np.exp(scaled - peak))))))
        else:
            raise ValueError(f"unsupported aggregation mode: {mode}")

    ranked = sorted(by_contact.items(), key=lambda item: (-item[1], str(item[0])))
    top_contact, top_score = ranked[0]
    second_contact, second_score = (ranked[1] if len(ranked) > 1 else (None, None))
    margin = (top_score - second_score) if second_score is not None else None
    return {
        "by_contact": by_contact,
        "ranked": ranked,
        "top_contact": top_contact,
        "top_score": float(top_score),
        "second_contact": second_contact,
        "second_score": float(second_score) if second_score is not None else None,
        "margin": float(margin) if margin is not None else None,
    }


def qmf_feature_vector(score, enroll_quality, probe_quality, cohort_std_enroll=0.0, cohort_std_probe=0.0):
    """Build the 5-dim QMF feature vector for one (enrollment, probe) trial."""
    min_dur = max(min(enroll_quality.duration_s, probe_quality.duration_s), 0.1)
    min_snr = min(enroll_quality.snr_db, probe_quality.snr_db)
    min_norm = max(min(enroll_quality.pre_norm, probe_quality.pre_norm), 1e-3)
    return np.asarray([
        float(score),
        math.log(min_dur),
        float(min_snr),
        math.log(min_norm),
        float(cohort_std_enroll + cohort_std_probe),
    ], dtype=np.float64)


def fit_qmf_calibrator(features, labels, *, l2=1.0, max_iter=50, tol=1e-7):
    """Fit L2-regularized logistic regression QMF calibrator using deterministic IRLS."""
    X = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.size or X.shape[0] < 4:
        raise ValueError("QMF fitting requires at least 4 samples with matching labels")
    if not np.all(np.isfinite(X)) or not set(y.tolist()).issubset({0.0, 1.0}):
        raise ValueError("features must be finite and labels must be binary (0/1)")
    if len(set(y.tolist())) < 2:
        raise ValueError("QMF fitting requires both positive and negative trials")

    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0)
    stds = np.where(stds < 1e-6, 1.0, stds)
    Xs = (X - means) / stds
    design = np.hstack([np.ones((Xs.shape[0], 1), dtype=np.float64), Xs])

    dim = design.shape[1]
    theta = np.zeros(dim, dtype=np.float64)
    reg = np.eye(dim, dtype=np.float64) * float(l2)
    reg[0, 0] = 0.0  # Do not regularize intercept.

    # Class-balanced sample weights so imbalanced target/impostor ratios do not skew calibration.
    pos = float(np.sum(y == 1.0))
    neg = float(np.sum(y == 0.0))
    sample_weights = np.where(y == 1.0, 0.5 / pos, 0.5 / neg) * y.size

    for _ in range(max_iter):
        logits = np.clip(design @ theta, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = design.T @ (sample_weights * (probs - y)) + reg @ theta
        w = sample_weights * np.maximum(probs * (1.0 - probs), 1e-8)
        hessian = (design.T * w) @ design + reg
        try:
            step = np.linalg.solve(hessian, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, grad, rcond=None)[0]
        theta -= step
        if float(np.linalg.norm(step)) < tol:
            break

    return {
        "version": 1,
        "feature_names": list(QMF_FEATURE_NAMES[:X.shape[1]]),
        "means": means.tolist(),
        "stds": stds.tolist(),
        "bias": float(theta[0]),
        "weights": theta[1:].tolist(),
    }


def apply_qmf_calibrator(calibrator, features):
    """Apply a fitted QMF calibrator and return calibrated log-odds (LLR)."""
    X = np.asarray(features, dtype=np.float64)
    single = X.ndim == 1
    if single:
        X = X.reshape(1, -1)
    means = np.asarray(calibrator["means"], dtype=np.float64)
    stds = np.asarray(calibrator["stds"], dtype=np.float64)
    weights = np.asarray(calibrator["weights"], dtype=np.float64)
    bias = float(calibrator["bias"])
    logits = ((X - means) / stds) @ weights + bias
    return float(logits[0]) if single else logits


def extract_tta_embedding(pcm_samples, extract_fn, *, sample_rate=16000, window_s=3.0, hop_s=1.5, min_tta_s=4.5):
    """Extract full + overlapping sub-window embeddings and fuse them into one L2-normalized vector.

    Returns (unit_embedding, full_pre_norm, window_count).
    """
    pcm = np.asarray(pcm_samples, dtype="<i2").reshape(-1)
    full_unit, full_norm = normalize_vector(extract_fn(pcm))
    duration_s = pcm.size / float(sample_rate)
    if duration_s < min_tta_s:
        return full_unit, full_norm, 1

    win_samples = int(round(window_s * sample_rate))
    hop_samples = int(round(hop_s * sample_rate))
    if win_samples <= 0 or hop_samples <= 0 or pcm.size <= win_samples:
        return full_unit, full_norm, 1

    embeddings = [full_unit]
    starts = list(range(0, pcm.size - win_samples + 1, hop_samples))
    if starts[-1] + win_samples < pcm.size:
        starts.append(pcm.size - win_samples)
    for start in starts:
        sub_unit, _ = normalize_vector(extract_fn(pcm[start:start + win_samples]))
        embeddings.append(sub_unit)

    # Give the full utterance weight 0.5 and the average of sub-windows weight 0.5.
    sub_mean = np.mean(np.stack(embeddings[1:], axis=0), axis=0)
    sub_mean_unit, _ = normalize_vector(sub_mean)
    fused, _ = normalize_vector(0.5 * full_unit + 0.5 * sub_mean_unit)
    return fused, full_norm, len(embeddings)


def fit_language_nap(vectors, languages, *, max_rank=None):
    """Fit a Nuisance Attribute Projection (NAP) basis capturing between-language shift.

    Given L2-normalized embeddings and per-utterance language labels (e.g. zh, en, ja),
    returns an orthonormal basis U of shape (rank, D) spanning the between-language
    centroid shift subspace so projecting out U reduces ZH <-> EN <-> JA mismatch.
    """
    mat = normalize_matrix(vectors)
    if len(languages) != mat.shape[0]:
        raise ValueError("languages length must match vectors rows")
    normalized_langs = [str(lang).strip().casefold() for lang in languages]
    unique_langs = sorted(set(normalized_langs))
    if len(unique_langs) < 2:
        raise ValueError("NAP requires at least 2 distinct language labels")

    global_mean = np.mean(mat, axis=0)
    shifted = []
    for lang in unique_langs:
        idx = [i for i, val in enumerate(normalized_langs) if val == lang]
        lang_mean = np.mean(mat[idx], axis=0)
        shifted.append(math.sqrt(len(idx)) * (lang_mean - global_mean))

    scatter = np.stack(shifted, axis=0)
    _, singular_values, vt = np.linalg.svd(scatter, full_matrices=False)
    rank = int(np.sum(singular_values > 1e-8))
    if rank == 0:
        return np.zeros((0, mat.shape[1]), dtype=np.float64)
    if max_rank is not None:
        if type(max_rank) is not int or max_rank < 1:
            raise ValueError("max_rank must be an integer >= 1")
        rank = min(rank, max_rank)
    return vt[:rank].astype(np.float64)


def apply_nap_projection(vectors, basis):
    """Project vectors orthogonally to the NAP language subspace and L2-renormalize."""
    basis_arr = np.asarray(basis, dtype=np.float64)
    arr = np.asarray(vectors, dtype=np.float64)
    single = arr.ndim == 1
    mat = arr.reshape(1, -1) if single else arr
    mat = normalize_matrix(mat)
    if basis_arr.size == 0:
        return mat[0] if single else mat
    if basis_arr.ndim != 2 or basis_arr.shape[1] != mat.shape[1]:
        raise ValueError("NAP basis dimension must match vector dimension")
    projected = mat - (mat @ basis_arr.T) @ basis_arr
    projected = normalize_matrix(projected)
    return projected[0] if single else projected


def cross_lingual_as_norm_scores(probe, gallery, cohort, *, nap_basis=None, top_k=DEFAULT_AS_NORM_TOP_K, std_floor=DEFAULT_STD_FLOOR):
    """Apply optional NAP language-subspace removal followed by Adaptive S-Norm."""
    if nap_basis is not None and np.asarray(nap_basis).size > 0:
        probe = apply_nap_projection(probe, nap_basis)
        gallery = apply_nap_projection(gallery, nap_basis)
        cohort = apply_nap_projection(cohort, nap_basis)
    return adaptive_s_norm_scores(probe, gallery, cohort, top_k=top_k, std_floor=std_floor)


def pool_session_embeddings(probes):
    """Fuse multiple utterances from one diarized speaker track into a single noise-resistant centroid.

    When >= 3 utterances are provided, down-weights outlier/noisy turns by their
    cosine agreement with the initial mean before computing the final unit vector.
    """
    mat = normalize_matrix(probes)
    if mat.shape[0] == 1:
        return mat[0]
    centroid, _ = normalize_vector(np.mean(mat, axis=0))
    if mat.shape[0] < 3:
        return centroid
    agreements = np.maximum(0.1, mat @ centroid)
    weighted = np.sum(mat * agreements[:, None], axis=0)
    fused, _ = normalize_vector(weighted)
    return fused
