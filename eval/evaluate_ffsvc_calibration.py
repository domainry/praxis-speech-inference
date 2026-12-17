"""Fit a public, diagnostic-only review interval on FFSVC visits F/S and test on new T utterances."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from calibrate_voiceprints import Trial, by_device_distance, rank_contacts, score_summary, threshold_between, tune_candidates
from evaluate_ffsvc_cross_visit import (
    ARCHIVE_BYTES, ARCHIVE_MD5, ARCHIVE_RECORD, DATASET, MAX_CLIPS, assess, choose_enrollment, compare,
    digest, holdout_names, load_metadata, ordered_enrollments, read_complete_wavs, read_verified_prefix, recorded_utterance,
)


def select_visits(names, seen, metadata):
    # Assign roles from the official roster, before inspecting the audio, scores or
    # even the set of speakers present in a particular archive prefix.
    people = sorted({row.speaker for row in metadata.values()})
    enrolled = set(people[::4] + people[1::4])
    unknown = {"S": set(people[2::4]), "T": set(people[3::4])}
    fresh = holdout_names(names, seen, metadata)
    references = {person: [] for person in sorted(enrolled)}
    probes = {"S": set(), "T": set()}
    used = set()
    for name in sorted(set(names) & metadata.keys()):
        clip = metadata[name]
        identity = recorded_utterance(clip)
        if identity in used:
            continue
        if clip.visit == "F":
            if clip.speaker not in enrolled or clip.distance_cm > 100:
                continue
            if len(references[clip.speaker]) < MAX_CLIPS:
                references[clip.speaker].append(name)
        else:
            if clip.distance_cm not in (100, 300) or (clip.visit == "T" and name not in fresh):
                continue
            if clip.speaker not in enrolled and clip.speaker not in unknown[clip.visit]:
                continue
            probes[clip.visit].add(name)
        used.add(identity)
    return references, probes


def fit_review_interval(trials):
    """Maximize balanced known/unknown accuracy first, then correct recommendations without false ones."""
    rows = [row for row in trials if row.score is not None]
    totals = Counter(row.known for row in rows)
    if not totals[True] or not totals[False]:
        raise ValueError("Visit S requires scored known and unknown speech.")
    scores = sorted({row.score for row in rows})
    choices = []
    for left, right in zip(scores, scores[1:]):
        threshold = threshold_between(left, right)
        accepted = sum(row.known and row.score >= threshold for row in rows)
        rejected = sum(not row.known and row.score < threshold for row in rows)
        # Integer numerator of balanced accuracy. Resolve ties in favor of
        # keeping known people available for manual review.
        choices.append((accepted * totals[False] + rejected * totals[True], accepted, threshold))
    if not choices or max(choices)[0] <= totals[False] * totals[True]:
        raise ValueError("Visit S cannot separate known and unknown speech better than chance.")
    review = max(choices)[2]
    population = {key: Counter(row.known for row in group) for key, group in by_device_distance(rows).items()}
    cutoffs = tune_candidates(rows, {"min_correct_candidate_rate": 0, "max_false_candidate_rate": 0},
                              review, population)
    if not cutoffs or not score_summary(rows, cutoffs)["known"].get("correct_candidate"):
        raise ValueError("No correct candidate survives the visit S false-candidate constraint.")
    return cutoffs


def to_trials(probes):
    return [Trial(row["expected_known"], row.get("correct_top_rank", False), row.get("score"), row.get("gap"),
                  row["distance_cm"], device=row["device"], session=name)
            for name, row in probes.items() if row["comparison"] != "enrollment_rejected"]


def summarize(probes, cutoffs):
    rows = to_trials(probes)
    missing = Counter((row["device"], row["distance_cm"]) for row in probes.values()
                      if row["comparison"] == "enrollment_rejected")
    groups = by_device_distance(rows)
    for distance in (100, 300):
        if {row.known for row in rows if row.distance_cm == distance and row.score is not None} != {True, False}:
            raise ValueError(f"Missing scored known or unknown speech at {distance} cm.")
    return {
        "planned_trials": len(probes),
        "missing_enrollment": sum(missing.values()),
        "totals": score_summary(rows, cutoffs),
        "by_device_distance": [
            {"device": device, "distance_cm": distance, "missing_enrollment": missing[device, distance],
             "counts": score_summary(groups[device, distance], cutoffs)}
            for device, distance in sorted(set(groups) | set(missing))
        ],
        "scored_people": {label: sorted({probes[row.session]["speaker"] for row in rows
                                         if row.score is not None and row.known == known})
                          for label, known in (("known", True), ("unknown", False))},
        "probes": probes,
    }


def rescore_probes(probes, gallery, vectors):
    """Use identical speakers and quality outcomes, changing only their enrolled samples."""
    updated = {}
    for name, row in probes.items():
        if row["comparison"] != "scored":
            updated[name] = row
            continue
        (leader, score), (_, second) = rank_contacts(vectors[name], gallery)[:2]
        updated[name] = dict(row, highest_contact=leader, score=score, gap=score - second,
                             correct_top_rank=leader == row["speaker"])
    return updated


def replay_gallery(probes, gallery, vectors):
    return to_trials(rescore_probes(probes, gallery, vectors))


def compare_enrollment_counts(choices, results, vectors, baseline):
    # Each F recording contributes at most one channel. Do not use S or T to
    # decide which reference is first or to replace a failed enrollment.
    ordered = {person: ordered_enrollments(names, results, vectors)
               for person, names in choices.items()}
    original = baseline["diagnostic_cutoffs"]
    comparisons = []
    for count in range(1, MAX_CLIPS + 1):
        selected = {person: names[:count] for person, names in ordered.items() if names}
        gallery = [(person, np.asarray(vectors[name], dtype=np.float32).tolist())
                   for person, names in selected.items() for name in names]
        calibration = replay_gallery(baseline["calibration"]["probes"], gallery, vectors)
        try:
            fitted = fit_review_interval(calibration)
        except ValueError as failure:
            # Keep the fixed-cutoff comparison even if S cannot establish new cutoffs.
            fitted = None
            fit_error = str(failure)
        validation = replay_gallery(baseline["validation"]["probes"], gallery, vectors)
        comparison = {"max_per_person": count, "references": len(gallery), "selected": selected,
                      "fitted_on_s": fitted}
        if fitted is None:
            comparison["fit_error"] = fit_error
        for split, trials in (("calibration", calibration), ("validation", validation)):
            comparison[split] = {
                "fixed": score_summary(trials, original),
                "refitted": score_summary(trials, fitted) if fitted else None,
                "by_device_distance": [
                    {"device": device, "distance_cm": distance, "fixed": score_summary(group, original),
                     "refitted": score_summary(group, fitted) if fitted else None}
                    for (device, distance), group in sorted(by_device_distance(trials).items())
                ],
            }
        comparisons.append(comparison)
    return comparisons


def evaluate(choices, probes, metadata, official_trials, results, vectors):
    # Match storage precision in the Recorder vault, keeping live probes unrounded.
    selected = {person: choose_enrollment(names, results, vectors) if names else None
                for person, names in choices.items()}
    scoring = dict(vectors)
    for name in selected.values():
        if name in vectors:
            scoring[name] = np.asarray(vectors[name], dtype=np.float32).tolist()
    for field in ("source_sha256", "wav_sha256"):
        if len({row[field] for row in results.values()}) != len(results):
            raise ValueError("Audio repeated across selected utterances.")

    def run(visit):
        return compare(selected, probes[visit], metadata, results, scoring, official_trials)

    calibration = run("S")
    cutoffs = fit_review_interval(to_trials(calibration["probes"]))
    validation = run("T")
    first = {person for person, names in choices.items() if names and names[0] in vectors}
    registered = set(calibration["usable_enrollment_speakers"])
    later = sorted(registered - first)
    return {
        "registration": {
            "planned": len(choices), "first_clip_usable": len(first), "selected_usable": len(registered),
            "recovered_by_later_clip": later,
            "missing": sorted(choices.keys() - registered),
            "validation_probes_enabled_by_recovery": sum(
                row["speaker"] in later and row["comparison"] == "scored"
                for row in validation["probes"].values()
            ),
        },
        "enrollment_candidates": {person: {name: results[name] for name in names} for person, names in choices.items()},
        "enrollment": calibration["enrollment"],
        "usable_enrollment_speakers": calibration["usable_enrollment_speakers"],
        "diagnostic_cutoffs": cutoffs,
        "calibration": summarize(calibration["probes"], cutoffs),
        "validation": summarize(validation["probes"], cutoffs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-enrollment-counts", action="store_true",
                        help="Replay 1–4 F references per speaker using both fixed and S-only refitted cutoffs.")
    for name in ("archive", "previous_prefix", "metadata", "trial_keys", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    size = args.archive.stat().st_size
    if size > ARCHIVE_BYTES or (size == ARCHIVE_BYTES and digest(args.archive, "md5") != ARCHIVE_MD5):
        parser.error("Invalid FFSVC2022 development archive.")
    metadata, official_trials = load_metadata(args.metadata, args.trial_keys)
    previous = read_verified_prefix(args.archive, args.previous_prefix)
    names = [name for name, _ in read_complete_wavs(args.archive, size < ARCHIVE_BYTES)]
    choices, probes = select_visits(names, previous, metadata)
    planned = {name for group in choices.values() for name in group} | probes["S"] | probes["T"]
    results, vectors, version = assess(args.archive, size < ARCHIVE_BYTES, planned)
    report = {
        "status": "diagnostic", "dataset": DATASET, "record": ARCHIVE_RECORD,
        "study": "https://www.isca-archive.org/ffsvc_2022/qin22_ffsvc.pdf",
        "archive": {"bytes": size, "sha256": digest(args.archive, "sha256"), "complete_members": len(names)},
        "previous_prefix": {"bytes": args.previous_prefix.stat().st_size,
                            "sha256": digest(args.previous_prefix, "sha256"), "complete_members": len(previous)},
        "inference": dict(zip(("model", "model_revision", "quality_version"), version, strict=True)),
        "selection": "Sorted people in groups of four. First two enroll from up to four F clips at <=1m. "
                     "Third supplies unknown S speech, fourth unknown T speech. S/T probes at 1m or 3m. "
                     "One channel per utterance. T excludes all utterances in the previous prefix.",
        "fit": "S only. Maximize balanced accuracy of known vs unknown over scored probes. Above the review "
               "boundary maximize correct candidates with zero wrong candidates in S using Recorder's cutoff search.",
        "limits": "Public short clips across three visits. No per-clip calendar dates or Recorder annotations. "
                  "Quality failures and failed enrollments do not count as correctly rejected strangers. "
                  "This report is not a deployable profile.",
        **evaluate(choices, probes, metadata, official_trials, results, vectors),
    }
    if args.compare_enrollment_counts:
        report["enrollment_count_comparison"] = compare_enrollment_counts(choices, results, vectors, report)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
