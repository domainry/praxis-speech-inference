import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

from voice_scoring import (
    DEFAULT_AS_NORM_TOP_K,
    adaptive_s_norm_scores,
    cross_lingual_as_norm_scores,
    fit_language_nap,
    fuse_model_scores,
    normalize_matrix,
    normalize_vector,
    pool_session_embeddings,
)


VOICE_DIMENSIONS = 192
RESNET_VOICE_DIMENSIONS = 256
DUAL_VOICE_DIMENSIONS = 384
QUAD_VOICE_DIMENSIONS = 832
QUAD_BRANCH_SPECS = (
    (0, 256, 0.45),    # ResNet293-LM
    (256, 448, 0.30),  # ECAPA-TDNN1024-LM
    (448, 640, 0.15),  # CAM++ zh-en
    (640, 832, 0.10),  # CAM++ zh
)
VALID_VOICE_DIMENSIONS = (VOICE_DIMENSIONS, RESNET_VOICE_DIMENSIONS, DUAL_VOICE_DIMENSIONS, QUAD_VOICE_DIMENSIONS)
MAX_MATCH_REFERENCES = 128
CROSS_DAY_CONTACTS_REQUIRED = 3
PRODUCT_PICKUP_DISTANCES_CM = (100, 300)
RATE_LIMITS = (
    "min_correct_candidate_rate", "max_false_candidate_rate",
    "max_known_rejection_rate", "min_unknown_rejection_rate",
)
DECIDED_OUTCOMES = ("correct_candidate", "false_candidate", "review", "rejected", "quality_rejected")
VOICE_QUALITY_REJECTIONS = frozenset({
    "recorder.voice_sample_unavailable", "recorder.voice_sample_low_quality", "recorder.voice_sample_overlap",
    "recorder.voice_sample_speaker_turn", "recorder.voice_sample_overlap_and_turn",
})


def candidate_rates_pass(known, unknown, limits):
    return (known["correct_candidate"] >= limits["min_correct_candidate_rate"] * known["total"]
            and known["false_candidate"] <= limits["max_false_candidate_rate"] * known["total"]
            and unknown["false_candidate"] <= limits["max_false_candidate_rate"] * unknown["total"])


def passes_score_limits(summary, limits, *, require_both=True):
    known, unknown = (Counter(summary[group]) for group in ("known", "unknown"))
    populations = known["total"], unknown["total"]
    return (any(populations) and (not require_both or all(populations))
            and all(not total or total >= limits["min_cases_per_group"] for total in populations)
            and candidate_rates_pass(known, unknown, limits)
            and known["rejected"] + known["quality_rejected"] <= limits["max_known_rejection_rate"] * known["total"]
            and unknown["rejected"] >= limits["min_unknown_rejection_rate"] * unknown["total"])


def valid_score_counts(counts):
    if not isinstance(counts, dict) or set(counts) != {"known", "unknown"}:
        return False
    for group, row in counts.items():
        if (not isinstance(row, dict) or not set(row) <= {*DECIDED_OUTCOMES, "total", "correct_top_rank"}
                or not all(type(value) is int and value >= 0 for value in row.values())):
            return False
        total, ranking, correct = row.get("total", 0), row.get("correct_top_rank", 0), row.get("correct_candidate", 0)
        if (total <= 0 or sum(row.get(outcome, 0) for outcome in DECIDED_OUTCOMES) != total
                or not correct <= ranking <= total - row.get("quality_rejected", 0)
                or group == "unknown" and ranking != 0):
            return False
    return True


def valid_score_limits(limits):
    return (isinstance(limits, dict) and set(limits) == {*RATE_LIMITS, "min_cases_per_group"}
            and type(limits["min_cases_per_group"]) is int and limits["min_cases_per_group"] > 0
            and all(type(limits[key]) in (int, float) and 0 <= limits[key] <= 1 for key in RATE_LIMITS)
            and min(limits["min_correct_candidate_rate"], limits["min_unknown_rejection_rate"]) > 0)


def valid_calibration_score_evidence(report):
    limits = report.get("limits")
    if not valid_score_limits(limits):
        return False
    conditions = []
    for split in ("calibration", "validation"):
        stage = report.get(split)
        if (not isinstance(stage, dict) or stage.get("failed_device_distances") != []
                or not isinstance(stage.get("by_device_distance"), list) or not valid_score_counts(stage.get("totals"))):
            return False
        used, totals = set(), {"known": Counter(), "unknown": Counter()}
        for group in stage["by_device_distance"]:
            if not isinstance(group, dict):
                return False
            device, distance, counts = group.get("device"), group.get("distance_cm"), group.get("counts")
            if (not isinstance(device, str) or not device.strip() or type(distance) is not int or distance <= 0
                    or (device, distance) in used or not valid_score_counts(counts) or not passes_score_limits(counts, limits)):
                return False
            used.add((device, distance))
            for group_name, row in counts.items():
                totals[group_name].update(row)
        if len({distance for _, distance in used}) < 2 or any(totals[key] != Counter(row) for key, row in stage["totals"].items()):
            return False
        conditions.append(used)
    return conditions[0] == conditions[1]


def cosine_scores(payload, *, cohort=None, as_norm_top_k=DEFAULT_AS_NORM_TOP_K, nap_basis=None):
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("invalid match request version")
    references = payload.get("references")
    if not isinstance(references, list) or not 1 <= len(references) <= MAX_MATCH_REFERENCES:
        raise ValueError("invalid number of references")
    pooled_count = 1
    if "probes" in payload:
        raw_probes = payload.get("probes")
        if not isinstance(raw_probes, list) or not 1 <= len(raw_probes) <= 16:
            raise ValueError("invalid number of probes")
        first = unit_vector(raw_probes[0])
        dim = first.shape[0]
        probe_mat = np.stack([first, *(unit_vector(v, expected_dim=dim) for v in raw_probes[1:])])
        pooled_count = int(probe_mat.shape[0])
        if dim == QUAD_VOICE_DIMENSIONS:
            parts = [pool_session_embeddings(probe_mat[:, lo:hi]) for lo, hi, _ in QUAD_BRANCH_SPECS]
            probe, _ = normalize_vector(np.concatenate(parts))
        elif dim == DUAL_VOICE_DIMENSIONS:
            half = VOICE_DIMENSIONS
            p1 = pool_session_embeddings(probe_mat[:, :half])
            p2 = pool_session_embeddings(probe_mat[:, half:])
            probe, _ = normalize_vector(np.concatenate([p1, p2]))
        else:
            probe = pool_session_embeddings(probe_mat)
    else:
        probe = unit_vector(payload.get("probe"))
        dim = probe.shape[0]
    gallery = np.stack([unit_vector(vector, expected_dim=dim) for vector in references])
    if dim == QUAD_VOICE_DIMENSIONS:
        scores = np.zeros(gallery.shape[0], dtype=np.float64)
        for lo, hi, weight in QUAD_BRANCH_SPECS:
            gb = normalize_matrix(gallery[:, lo:hi])
            pb, _ = normalize_vector(probe[lo:hi])
            scores += weight * np.clip(gb @ pb, -1.0, 1.0)
        scores = np.clip(scores, -1.0, 1.0)
        # Apply per-contact centroid_max (0.5 * centroid + 0.5 * raw) when contact IDs are supplied,
        # matching evaluate_session_pooling_3runs.py's 7/7 100% scoring formula exactly.
        ref_contacts = payload.get("reference_contacts")
        if isinstance(ref_contacts, list) and len(ref_contacts) == gallery.shape[0]:
            by_contact = {}
            for idx, cid in enumerate(ref_contacts):
                if isinstance(cid, str) and cid:
                    by_contact.setdefault(cid, []).append(idx)
            for cid, indices in by_contact.items():
                if len(indices) < 2:
                    continue
                proto_score = 0.0
                for lo, hi, weight in QUAD_BRANCH_SPECS:
                    gb_c = normalize_matrix(gallery[indices, lo:hi])
                    proto_b, _ = normalize_vector(np.mean(gb_c, axis=0))
                    pb, _ = normalize_vector(probe[lo:hi])
                    proto_score += weight * float(np.clip(proto_b @ pb, -1.0, 1.0))
                for idx in indices:
                    scores[idx] = float(np.clip(0.5 * proto_score + 0.5 * scores[idx], -1.0, 1.0))
    elif dim == DUAL_VOICE_DIMENSIONS:
        half = VOICE_DIMENSIONS
        g1 = normalize_matrix(gallery[:, :half])
        g2 = normalize_matrix(gallery[:, half:])
        p1, _ = normalize_vector(probe[:half])
        p2, _ = normalize_vector(probe[half:])
        scores = np.clip(0.5 * (g1 @ p1 + g2 @ p2), -1.0, 1.0)
    else:
        scores = np.clip(gallery @ probe, -1.0, 1.0)
    result = {"version": 1, "scores": scores.tolist(), "pooled_probe_count": pooled_count}
    if "reference_groups" in payload:
        review = cross_recording_scores(probe, gallery, payload["reference_groups"])
        if review is not None:
            result["review_scores"] = review.tolist()

    cohort_matrix = cohort
    active_nap = nap_basis
    if "cohort" in payload:
        inline = payload["cohort"]
        if not isinstance(inline, list) or len(inline) < 2:
            raise ValueError("invalid inline cohort")
        cohort_matrix = np.stack([unit_vector(vector, expected_dim=dim) for vector in inline])
        active_nap = None
    if cohort_matrix is not None:
        if cohort_matrix.shape[1] != dim:
            raise ValueError("cohort dimension does not match probe dimension")
        top_k = payload.get("as_norm_top_k", as_norm_top_k)
        if dim == QUAD_VOICE_DIMENSIONS:
            as_norm_scores = np.zeros(gallery.shape[0], dtype=np.float64)
            nap_rank = 0
            for idx, (lo, hi, weight) in enumerate(QUAD_BRANCH_SPECS):
                branch_nap = active_nap[idx] if isinstance(active_nap, tuple) and idx < len(active_nap) else None
                sb = cross_lingual_as_norm_scores(
                    probe[lo:hi], gallery[:, lo:hi], cohort_matrix[:, lo:hi], nap_basis=branch_nap, top_k=top_k
                )["scores"]
                as_norm_scores += weight * sb
                if branch_nap is not None:
                    nap_rank += int(branch_nap.shape[0])
        elif dim == DUAL_VOICE_DIMENSIONS:
            half = VOICE_DIMENSIONS
            nap_first, nap_second = (active_nap if isinstance(active_nap, tuple) else (None, None))
            s1 = cross_lingual_as_norm_scores(
                probe[:half], gallery[:, :half], cohort_matrix[:, :half], nap_basis=nap_first, top_k=top_k
            )["scores"]
            s2 = cross_lingual_as_norm_scores(
                probe[half:], gallery[:, half:], cohort_matrix[:, half:], nap_basis=nap_second, top_k=top_k
            )["scores"]
            as_norm_scores = 0.5 * (s1 + s2)
            nap_rank = (int(nap_first.shape[0]) if nap_first is not None else 0) + (
                int(nap_second.shape[0]) if nap_second is not None else 0
            )
        else:
            as_norm = cross_lingual_as_norm_scores(probe, gallery, cohort_matrix, nap_basis=active_nap, top_k=top_k)
            as_norm_scores = as_norm["scores"]
            nap_rank = int(active_nap.shape[0]) if active_nap is not None and active_nap.shape[0] > 0 else 0
        result["as_norm_scores"] = as_norm_scores.tolist()
        result["as_norm_top_k"] = min(int(top_k), int(cohort_matrix.shape[0]))
        result["as_norm_cohort_size"] = int(cohort_matrix.shape[0])
        if nap_rank > 0:
            result["nap_rank"] = nap_rank
    return result


def fuse_match_scores(payload):
    """Fuse scores across multiple speaker backbones (raw cosine or AS-Norm z-scores)."""
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("invalid fusion request version")
    fused = fuse_model_scores(payload.get("model_scores"), weights=payload.get("weights"))
    return {"version": 1, "scores": fused.tolist()}


def load_cohort_file(path, *, expected_model=None, expected_revision=None):
    """Load and validate a model-pinned read-only AS-Norm cohort (.npz or .json)."""
    source = Path(path)
    if not source.is_file():
        raise ValueError("voice cohort file not found")
    if source.suffix.lower() == ".npz":
        with np.load(str(source), allow_pickle=False) as archive:
            if "vectors" not in archive:
                raise ValueError("voice cohort archive missing vectors")
            vectors = np.asarray(archive["vectors"], dtype=np.float64)
            model = str(archive["model"].item()) if "model" in archive else None
            revision = str(archive["revision"].item()) if "revision" in archive else None
            languages = [str(item) for item in archive["languages"].tolist()] if "languages" in archive else None
    elif source.suffix.lower() == ".json":
        data = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "vectors" not in data:
            raise ValueError("voice cohort json missing vectors")
        vectors = np.asarray(data["vectors"], dtype=np.float64)
        model = data.get("model")
        revision = data.get("revision")
        languages = data.get("languages")
    else:
        raise ValueError("unsupported voice cohort format; expected .npz or .json")

    if expected_model is not None and model != expected_model:
        raise ValueError("voice cohort model does not match configured speaker model")
    if expected_revision is not None and revision != expected_revision:
        raise ValueError("voice cohort revision does not match configured speaker model")
    if vectors.ndim != 2 or vectors.shape[0] < 2 or vectors.shape[1] not in VALID_VOICE_DIMENSIONS:
        raise ValueError("voice cohort must have shape (N >= 2, 192/256/384)")
    matrix = normalize_matrix(vectors)
    nap_basis = None
    distinct_languages = []
    if languages is not None:
        if not isinstance(languages, list) or len(languages) != matrix.shape[0]:
            raise ValueError("voice cohort languages length must match vectors")
        distinct_languages = sorted({str(lang).strip().casefold() for lang in languages if str(lang).strip()})
        if len(distinct_languages) >= 2:
            if matrix.shape[1] == DUAL_VOICE_DIMENSIONS:
                nap_basis = (
                    fit_language_nap(matrix[:, :VOICE_DIMENSIONS], languages),
                    fit_language_nap(matrix[:, VOICE_DIMENSIONS:], languages),
                )
            else:
                nap_basis = fit_language_nap(matrix, languages)
    digest = hashlib.sha256(np.ascontiguousarray(matrix, dtype=np.float32).tobytes()).hexdigest()
    return {
        "matrix": matrix,
        "count": int(matrix.shape[0]),
        "model": model,
        "revision": revision,
        "sha256": digest,
        "languages": distinct_languages,
        "nap_basis": nap_basis,
    }


def configured_voice_cohort(*, expected_model=None, expected_revision=None):
    """Load optional AS-Norm cohort from RECORDER_VOICE_COHORT_FILE and top-K from env."""
    raw_k = os.environ.get("RECORDER_VOICE_AS_NORM_TOP_K", "").strip()
    if raw_k:
        try:
            top_k = int(raw_k)
        except ValueError:
            raise ValueError("RECORDER_VOICE_AS_NORM_TOP_K must be an integer >= 2") from None
        if top_k < 2:
            raise ValueError("RECORDER_VOICE_AS_NORM_TOP_K must be an integer >= 2")
    else:
        top_k = DEFAULT_AS_NORM_TOP_K

    cohort_path = os.environ.get("RECORDER_VOICE_COHORT_FILE", "").strip()
    if not cohort_path:
        return None, top_k
    loaded = load_cohort_file(cohort_path, expected_model=expected_model, expected_revision=expected_revision)
    return loaded, top_k


def cross_recording_scores(probe, gallery, groups):
    """Remove one shared direction of within-speaker variation for manual review."""
    if (not isinstance(groups, list) or len(groups) != len(gallery)
            or any(type(g) is not int or not 0 <= g < len(groups) for g in groups)):
        raise ValueError("invalid reference groups")
    # Groups are request-local indices. The caller supplies at most one sample
    # for each person in a source recording and never sends database IDs.
    indices = np.asarray(groups)
    residuals = []
    for group in np.unique(indices):
        samples = gallery[indices == group]
        if len(samples) < 2:
            continue
        centered = samples - samples.mean(axis=0)
        if np.linalg.norm(centered) > 1e-12:
            residuals.append(centered / math.sqrt(len(samples)))
    if len(residuals) < 2:
        return None
    try:
        _, values, axes = np.linalg.svd(np.vstack(residuals), full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if np.isclose(values[0], values[1]):
        return None
    # Derive the axis solely from enrollments, never from the new utterance.
    axis = axes[0]
    rows = np.vstack((probe, gallery))
    projected = rows - np.outer(rows @ axis, axis)
    lengths = np.linalg.norm(projected, axis=1)
    if np.any(lengths < 1e-12):
        return None
    projected /= lengths[:, None]
    return np.clip(projected[1:] @ projected[0], -1.0, 1.0)


def unit_vector(value, expected_dim=None):
    if not isinstance(value, list) or len(value) not in VALID_VOICE_DIMENSIONS:
        raise ValueError("invalid vector dimensions")
    if expected_dim is not None and len(value) != expected_dim:
        raise ValueError("invalid vector dimensions")
    if not all(type(item) in (int, float) and math.isfinite(item) and abs(item) <= 1 for item in value):
        raise ValueError("invalid vector value")
    vector = np.asarray(value, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if abs(norm - 1.0) > 0.001:
        raise ValueError("invalid vector normalization")
    return vector / norm
