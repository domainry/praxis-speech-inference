"""Freeze F enrollments and S cutoffs before testing new T speech from a longer FFSVC prefix."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from calibrate_voiceprints import score_summary
from evaluate_ffsvc_calibration import (
    evaluate, fit_review_interval, rescore_probes, select_visits, summarize, to_trials,
)
from evaluate_ffsvc_cross_visit import (
    ARCHIVE_BYTES, ARCHIVE_MD5, assess, compare, digest, load_metadata, ordered_enrollments,
    read_complete_wavs, read_verified_prefix,
)
from evaluate_voice_reference_review import compare_reference
from voice_match import unit_vector


def galleries(selected, vectors):
    """All strategies use the same enrolled people and at most two distinct F utterances."""
    single, maximum, average = [], [], []
    for person, names in selected.items():
        samples = [np.asarray(vectors[name], dtype=np.float32).tolist() for name in names]
        single.append((person, samples[0]))
        maximum.extend((person, sample) for sample in samples)
        if len(samples) == 1:
            average.append((person, samples[0]))
            continue
        center = sum(unit_vector(sample) for sample in samples)
        norm = np.linalg.norm(center)
        if norm < 1e-12:
            raise ValueError("Enrollment vectors have no usable center.")
        average.append((person, (center / norm).tolist()))
    return {"single": single, "maximum_of_two": maximum, "normalized_average": average}


def fit_strategies(choices, results, vectors, calibration):
    selected = {}
    for person, names in choices.items():
        ordered = ordered_enrollments(names, results, vectors)
        if ordered:
            selected[person] = ordered[:2]
    strategies = {}
    for method, gallery in galleries(selected, vectors).items():
        trials = to_trials(rescore_probes(calibration, gallery, vectors))
        thresholds = fit_review_interval(trials)
        strategies[method] = (gallery, thresholds, score_summary(trials, thresholds))
    return selected, strategies


def known_outcomes(probes, cutoffs):
    """Disjoint causes, including enrollment and quality failures before any ranking."""
    counts = Counter()
    for row in probes.values():
        if not row["expected_known"]:
            continue
        if row["comparison"] != "scored":
            counts[row["comparison"]] += 1
        elif not row["correct_top_rank"]:
            counts["wrong_top_rank"] += 1
        else:
            score = row["score"] >= cutoffs["candidate_threshold"]
            gap = row["gap"] >= cutoffs["minimum_gap"]
            counts[{(True, True): "correct_candidate", (False, False): "below_both",
                    (False, True): "below_score_only", (True, False): "below_gap_only"}[score, gap]] += 1
    return dict(counts)


def compare_methods(strategies, selected, vectors, probes):
    output = {}
    for method, (gallery, cutoffs, calibration) in strategies.items():
        rescored = rescore_probes(probes, gallery, vectors)
        group = summarize(rescored, cutoffs)
        group.pop("probes")
        scores = {name: {k: row[k] for k in ("highest_contact", "score", "gap", "correct_top_rank")}
                  for name, row in rescored.items() if row["comparison"] == "scored"}
        output[method] = dict(cutoffs=cutoffs, calibration=calibration, followup=group,
                              known_outcomes=known_outcomes(rescored, cutoffs), scores=scores)

    # A listening reference can differ from the calibrated leader. It never
    # implies that an unknown person has been identified.
    review = Counter()
    for name, row in probes.items():
        if row["comparison"] != "scored":
            continue
        result = compare_reference(selected, vectors, name)
        if row["expected_known"]:
            before = result["original"]["person"] == row["speaker"]
            after = result["reference"] == row["speaker"]
            review["known"] += 1
            review["correct_before"] += before
            review["correct_after"] += after
            review["lost_correct"] += before and not after
        else:
            review["unknown"] += 1
            review["unknown_reference_changes"] += result["changed"]
    return output, dict(review)


def verify_baseline(baseline, regenerated, version):
    if baseline.get("status") != "diagnostic" or baseline.get("inference") != version:
        raise ValueError("Baseline inference configuration changed.")
    for field, value in regenerated.items():
        if baseline.get(field) != value:
            raise ValueError(f"Original F/S/T replay differs from the baseline in {field}.")


def check_distinct(original, followup):
    for field in ("source_sha256", "wav_sha256"):
        hashes = {row[field] for row in original.values()}
        for row in followup.values():
            value = row[field]
            if value in hashes:
                raise ValueError(f"Repeated {field} in the follow-up audio.")
            hashes.add(value)


def run(archive, prefix, previous, metadata_path, trials_path, baseline_path):
    baseline = json.loads(baseline_path.read_bytes())
    size = archive.stat().st_size
    if size > ARCHIVE_BYTES or (size == ARCHIVE_BYTES and digest(archive, "md5") != ARCHIVE_MD5):
        raise ValueError("Invalid FFSVC development archive.")
    original = read_verified_prefix(archive, prefix)
    prior = read_verified_prefix(prefix, previous)
    for key, path, members in (("archive", prefix, original), ("previous_prefix", previous, prior)):
        identity = dict(bytes=path.stat().st_size, sha256=digest(path, "sha256"), complete_members=len(members))
        if identity != baseline[key]:
            raise ValueError("Both baseline prefixes must match the original study.")
    metadata, official = load_metadata(metadata_path, trials_path)
    choices, visits = select_visits(original, prior, metadata)
    planned = {name for names in choices.values() for name in names} | visits["S"] | visits["T"]
    results, vectors, version = assess(prefix, True, planned)
    regenerated = evaluate(choices, visits, metadata, official, results, vectors)
    config = dict(zip(("model", "model_revision", "quality_version"), version, strict=True))
    verify_baseline(baseline, regenerated, config)

    selected, strategies = fit_strategies(choices, results, vectors, regenerated["calibration"]["probes"])
    if strategies["single"][1] != baseline["diagnostic_cutoffs"]:
        raise ValueError("The primary thresholds differ from the original study.")
    names = [name for name, _ in read_complete_wavs(archive, size < ARCHIVE_BYTES)]
    # Drop all newly available enrollments and calibration speech. Exclude
    # every prior T utterance, including its other microphones.
    fresh = select_visits(names, original, metadata)[1]["T"]
    if not fresh:
        raise ValueError("No new independent T probes.")
    later, probes, current = assess(archive, size < ARCHIVE_BYTES, fresh)
    if version != current:
        raise ValueError("Model or quality configuration changed between batches.")
    check_distinct(results, later)
    registered = {person: item["wav"] for person, item in regenerated["enrollment"].items()}
    references = {person: np.asarray(vectors[name], dtype=np.float32).tolist()
                  for person, name in registered.items() if name in vectors}
    pool = {registered[person]: vector for person, vector in references.items()} | probes
    rows = compare(registered, fresh, metadata, results | later, pool, official)["probes"]
    methods, review = compare_methods(strategies, selected, vectors | probes, rows)
    return dict(status="diagnostic", source=baseline["record"], baseline_sha256=digest(baseline_path, "sha256"),
                inference=config, archive=dict(bytes=size, sha256=digest(archive, "sha256"), complete_members=len(names)),
                selection="Frozen F and S, new T utterances at 1 m and 3 m. Speakers can recur across test batches.",
                limits="Public recordings without product enrollment receipts. No deployment profile.",
                original_clips=len(results), selected=selected, new_probes=rows, methods=methods,
                uncalibrated_two_reference_review=review)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "prefix", "previous", "metadata", "trial_keys", "baseline", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a new report file.")
    result = run(args.archive, args.prefix, args.previous, args.metadata, args.trial_keys, args.baseline)
    with args.report.open("x") as output:
        output.write(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
