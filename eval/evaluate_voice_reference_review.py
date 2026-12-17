"""Compare uncalibrated listening references across FFSVC2022 collection visits."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from evaluate_ffsvc_cross_visit import (ARCHIVE_BYTES, ARCHIVE_MD5, ARCHIVE_RECORD, DATASET, assess,
                                       choose_enrollment, digest, load_metadata, read_complete_wavs)
from voice_match import MAX_MATCH_REFERENCES, cosine_scores


def compare_reference(gallery, vectors, probe):
    entries = [(speaker, name) for speaker, names in gallery.items() for name in names]
    if len(gallery) < 2 or not 2 <= len(entries) <= MAX_MATCH_REFERENCES:
        raise ValueError("Review needs a complete gallery of at least two people in one batch.")
    if probe in {name for _, name in entries} or len({name for _, name in entries}) != len(entries):
        raise ValueError("Enrollment and probe recordings must be distinct.")
    groups = {person: index for index, person in enumerate(gallery)}
    # Product enrollments have already been stored in float32. The live probe
    # has not gone through the voice vault.
    scores = cosine_scores({
        "version": 1, "probe": vectors[probe], "reference_groups": [groups[person] for person, _ in entries],
        "references": [np.asarray(vectors[name], dtype=np.float32).tolist() for _, name in entries],
    })

    def rank(values):
        by_person = {person: [] for person in gallery}
        for (person, _), value in zip(entries, values, strict=True):
            by_person[person].append(value)
        top, second = sorted(by_person, key=lambda key: (-max(by_person[key]), key))[:2]
        runner_up = max(by_person[second])
        support = sum(value > runner_up for value in by_person[top])
        return dict(person=top, score=max(by_person[top]), runner_up=runner_up, leading_sources=support)

    raw = rank(scores["scores"])
    review = rank(scores["review_scores"]) if "review_scores" in scores else None
    selected = raw
    if (len(gallery[raw["person"]]) > 1 and raw["leading_sources"] == 1 and review is not None
            and raw["person"] != review["person"] and review["leading_sources"] >= 2):
        selected = review
    return dict(original=raw, review=review, reference=selected["person"], changed=selected is not raw)


def evaluate(metadata, results, vectors):
    people = sorted({metadata[key].speaker for key in results})
    # Fix the unknown identities before seeing quality or similarity scores.
    unknown = set(people[2::3])
    gallery = {}
    for person in people:
        if person in unknown:
            continue
        for visit in ("F", "S"):
            available = [key for key in sorted(vectors) if metadata[key].speaker == person and metadata[key].visit == visit]
            if available:
                gallery.setdefault(person, []).append(choose_enrollment(available, results, vectors))
    missing = set(people) - unknown - gallery.keys()
    trials = []
    totals = Counter(known=0, unknown=0, original_correct=0, reviewed_correct=0, lost_correct=0, unknown_reference_changes=0)
    registered = {results[name]["wav_sha256"] for names in gallery.values() for name in names}
    if len(registered) != sum(map(len, gallery.values())):
        raise ValueError("Repeated enrollment audio.")
    for name in sorted(results):
        clip = metadata[name]
        if clip.visit != "T":
            continue
        if results[name]["wav_sha256"] in registered:
            raise ValueError("An enrollment recording reappeared in visit T.")
        if clip.speaker in missing:
            totals["no_enrollment"] += 1
            continue
        known = clip.speaker in gallery
        group = "known" if known else "unknown"
        if name not in vectors:
            totals[group + "_quality_rejected"] += 1
            continue
        result = compare_reference(gallery, vectors, name)
        was_correct = result["original"]["person"] == clip.speaker
        now_correct = result["reference"] == clip.speaker
        totals[group] += 1
        totals["original_correct"] += was_correct
        totals["reviewed_correct"] += now_correct
        totals["lost_correct"] += was_correct and not now_correct
        totals["unknown_reference_changes"] += not known and result["changed"]
        trials.append(dict(sample=name, known=known, speaker=clip.speaker, device=clip.device,
                           distance_cm=clip.distance_cm, **result))
    if not totals["known"] or not totals["unknown"]:
        raise ValueError("Need both registered and unknown third-visit probes.")
    return dict(planned_people=len(people), missing_enrollment=sorted(missing), gallery=gallery,
                unknown_people=sorted(unknown), totals=dict(totals), trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("archive", "metadata", "trial_keys", "report"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--prefix-sha256", help="Pin a shorter development archive to a previously verified copy.")
    args = parser.parse_args()
    prefix = args.prefix_sha256 is not None
    checksum = digest(args.archive, "sha256")
    size = args.archive.stat().st_size
    if prefix:
        if not 0 < size < ARCHIVE_BYTES or args.prefix_sha256 != checksum:
            parser.error("Invalid prefix or checksum.")
    elif size != ARCHIVE_BYTES or digest(args.archive, "md5") != ARCHIVE_MD5:
        parser.error("The complete archive does not match the published checksum.")
    metadata, _ = load_metadata(args.metadata, args.trial_keys)
    names = {key for key, _ in read_complete_wavs(args.archive, prefix) if key in metadata}
    results, vectors, version = assess(args.archive, prefix, names)
    report = dict(mode="diagnostic", source=DATASET, archive_record=ARCHIVE_RECORD, archive_sha256=checksum,
                  archive_bytes=size, archive_is_prefix=prefix, version=version, audio=results,
                  protocol="Every third speaker held out. One quality-selected clip each from F and S, test on T.",
                  limits="Multiple clips per person. Reference ranks only. No product calibration or identity decisions.",
                  **evaluate(metadata, results, vectors))
    args.report.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n")
    print(report["totals"])


if __name__ == "__main__":
    main()
