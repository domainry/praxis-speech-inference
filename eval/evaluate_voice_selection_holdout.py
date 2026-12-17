"""Check voice candidate decisions on new speakers with synchronous 1 m and 3 m recordings."""

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path

from calibrate_voiceprints import MAX_CLIPS, Trial, zero_unknown_candidate_conflicts
from evaluate_3dspeaker_distance import ARCHIVE_MD5, DATASET, assess_audio, digest, read_setups
from evaluate_voice_gallery import rank
from evaluate_voice_probe_confirmation import confirmation, score_probe
from voice_match import unit_vector


PLACEMENTS = (("PC", "0.2M"), ("IPAD", "1M"), ("IPHONE", "3M"))
DIALECTS = ("JiLu Mandarin", "LiaoJiao Mandarin")
METHOD = "maximum_of_two"
POLICIES = ("first_qualified", "best_quality", "same_leader", "paired_mean")
MICROPHONES = tuple((device, round(float(distance.removesuffix("M")) * 100)) for device, distance in PLACEMENTS)


def partition(people, excluded):
    # Roles, utterances, and the gallery are fixed without looking at any scores.
    people = {key: rows for key, rows in sorted(people.items()) if key not in excluded}
    enrollments, probes = {}, []
    for index, (speaker, rows) in enumerate(people.items()):
        if len(rows) < 3 * MAX_CLIPS or any(
                tuple((clip.device, clip.distance_cm) for clip in group) != MICROPHONES for group in rows):
            raise ValueError("Missing paired microphone or insufficient complete utterances.")
        if len({group[0].utterance for group in rows}) != len(rows):
            raise ValueError("An utterance was reused for the same speaker.")
        if any(clip.speaker != speaker or clip.utterance != group[0].utterance for group in rows for clip in group):
            raise ValueError("The paired microphones must capture the same speaker and utterance.")
        if index % 2 == 0:
            enrollments[speaker] = [[group[0].name for group in rows[begin:begin + MAX_CLIPS]]
                                    for begin in (0, MAX_CLIPS)]
        for begin in range(2 * MAX_CLIPS, len(rows) - MAX_CLIPS + 1, MAX_CLIPS):
            batch = rows[begin:begin + MAX_CLIPS]
            probes.append((speaker, tuple(tuple(group[mic] for group in batch) for mic in (1, 2))))
    if len(enrollments) < 2 or len(people) == len(enrollments):
        raise ValueError("Need two new enrolled speakers and at least one new unknown speaker.")
    clips = {row[0] for speaker in enrollments for row in people[speaker][:2 * MAX_CLIPS]}
    clips.update(clip for _, pair in probes for batch in pair for clip in batch)
    return enrollments, probes, clips


def quality_order(names, audio):
    # Same order as preferVoiceMeasurement for untrimmed candidates.
    return sorted((name for name in names if audio[name]["result"] == "accepted"),
                  key=lambda name: (audio[name]["accepted_with_quiet_confirmation"],
                                    -audio[name]["selection_weight"], -audio[name]["duration_ms"]))


def compare_batch(batch, gallery, audio, vectors, threshold):
    names = [clip.name for clip in batch]
    order = quality_order(names, audio)
    scores = {}
    for name in names:
        if name in order:
            ranking = rank(vectors, gallery, unit_vector(vectors[name]))[METHOD]
            scores[name] = score_probe("accepted", ranking, threshold)
    first = next(iter(scores), None)
    missing = score_probe("unavailable", None, threshold)
    primary = scores[order[0]] if order else missing
    second = scores[order[1]] if len(order) > 1 else missing
    paired = confirmation(primary, second, threshold)
    same = len(order) < 2 or primary["leader"] == second["leader"]
    initial = scores.get(first, missing)
    return {
        "clips": names, "first_qualified_clip": first, "quality_order": order, "scores": scores, "paired": paired,
        "candidates": {
            "first_qualified": initial["leader"] if initial["candidate"] else None,
            "best_quality": primary["leader"] if primary["candidate"] else None,
            "same_leader": primary["leader"] if primary["candidate"] and same else None,
            "paired_mean": primary["leader"] if paired["candidate"] else None,
        },
    }


def summarize(rows):
    summary = {}
    for known, group in ((True, "known"), (False, "unknown")):
        selected = [row for row in rows if row["known"] == known]
        results = {}
        for method in POLICIES:
            hits = [row for row in selected if row["candidates"][method] == row["speaker"]]
            wrong = [row for row in selected if row["candidates"][method] not in (None, row["speaker"])]
            results[method] = {"correct": len(hits), "wrong": len(wrong),
                               "speakers_with_errors": len({row["speaker"] for row in wrong})}
        summary[group] = {
            "speakers": len({row["speaker"] for row in selected}), "trials": len(selected),
            "no_qualified_probe": sum(not row["quality_order"] for row in selected),
            "second_available": sum(len(row["quality_order"]) >= 2 for row in selected),
            "first_differs_from_best": sum(bool(row["quality_order"]) and row["first_qualified_clip"] != row["quality_order"][0]
                                           for row in selected),
            "outcomes": results,
        }
    return summary


def primary_outcome(view, speaker):
    if not view["quality_order"]:
        return "quality_rejected"
    candidate = view["candidates"]["best_quality"]
    if candidate is None:
        return "below_candidate_cutoffs"
    return "correct_candidate" if candidate == speaker else "false_candidate"


def paired_diagnostics(trials, audio):
    # Both devices capture the same utterances. Count each pair once.
    outcomes = {"known": Counter(), "unknown": Counter()}
    scored = {key: [] for key in trials[0]["views"]}
    for row in trials:
        labels = []
        for key, measurements in scored.items():
            view = row["views"][key]
            labels.append(primary_outcome(view, row["speaker"]))
            if view["quality_order"]:
                name = view["quality_order"][0]
                top = view["scores"][name]
                measurements.append(Trial(row["known"], top["leader"] == row["speaker"], top["score"], top["margin"],
                                          audio[name]["distance_cm"], device=audio[name]["device"], session=name))
        outcomes["known" if row["known"] else "unknown"][" -> ".join(labels)] += 1
    conflicts = {key: zero_unknown_candidate_conflicts(rows) for key, rows in scored.items()}
    conflicts["combined"] = zero_unknown_candidate_conflicts(row for rows in scored.values() for row in rows)
    return {"view_order": list(scored), "joint_best_quality_outcomes": outcomes,
            "zero_unknown_candidate_conflicts": conflicts}


def compare(enrollments, probes, audio, vectors, threshold):
    gallery = {}
    for speaker, blocks in enrollments.items():
        selected = [ordered[0] for block in blocks if (ordered := quality_order(block, audio))]
        if len(selected) == 2:
            gallery[speaker] = selected
    if len(gallery) < 2:
        raise ValueError("At least two contacts must have two qualified enrollments.")
    omitted = Counter()
    trials = []
    for speaker, pair in probes:
        if speaker in enrollments and speaker not in gallery:
            omitted[speaker] += 1
            continue
        views = {}
        for batch in pair:
            key = f"{batch[0].device}/{batch[0].distance_cm}cm"
            views[key] = compare_batch(batch, gallery, audio, vectors, threshold)
        trials.append({"speaker": speaker, "known": speaker in gallery,
                       "utterances": [clip.utterance for clip in pair[0]], "views": views})
    if {row["known"] for row in trials} != {True, False}:
        raise ValueError("Both known and unknown paired trials are required.")
    summary = {key: summarize([dict(row["views"][key], speaker=row["speaker"], known=row["known"]) for row in trials])
               for key in trials[0]["views"]}
    return {"planned_enrollments": enrollments, "qualified_gallery": gallery, "omitted_pairs_no_gallery": dict(omitted),
            "summary": summary, "paired_trials": trials, **paired_diagnostics(trials, audio)}


def study(archive, metadata, reports):
    source = reports / "two-reference-diagnostic.json"
    laptop = reports / "laptop-held-out.json"
    paired = reports / "paired-probe-fusion.json"
    hashes = {path.name: digest(path, "sha256") for path in (source, laptop, paired)}
    base, prior, reference = (json.loads(path.read_bytes()) for path in (source, laptop, paired))
    if (prior["threshold_source_sha256"] != hashes[source.name]
            or reference["threshold_reference_sha256"] != hashes[source.name]
            or digest(archive, "md5") != ARCHIVE_MD5 or base["3d_speaker"]["source_md5"] != ARCHIVE_MD5
            or digest(metadata, "sha256") != base["3d_speaker"]["metadata_sha256"]):
        raise ValueError("The source archive, metadata or threshold reference does not match the previous study.")
    cutoff = base["shared_thresholds"][METHOD]["calibration_threshold"]
    if (not cutoff or cutoff != reference["fixed_thresholds"][METHOD]
            or not all(isfinite(cutoff[key]) for key in ("score", "margin"))
            or not -1 <= cutoff["score"] <= 1 or not 0 < cutoff["margin"] <= 2):
        raise ValueError("Missing or inconsistent frozen candidate thresholds.")
    excluded = {row["speaker"] for block in (base["3d_speaker"]["sources"], prior["audio_fingerprints"],
                                             reference["source_audio"]) for row in block.values()}
    people = read_setups(metadata, 3 * MAX_CLIPS, {"paired": PLACEMENTS}, keep_all_utterances=True,
                         dialects=DIALECTS)["paired"]
    enrollments, probes, clips = partition(people, excluded)
    audio, vectors, version = assess_audio(archive, clips, include_weights=True)
    if list(version) != reference["version"]:
        raise ValueError("The deployed model or quality revision has changed since the paired-probe study.")
    if len({row["wav_sha256"] for row in audio.values()}) != len(audio):
        raise ValueError("Two test clips have identical audio.")
    return {
        "scope": "Public held-out speaker diagnostic. No deployment profile or calendar-day evidence.",
        "source": DATASET, "archive_md5": ARCHIVE_MD5, "metadata_sha256": base["3d_speaker"]["metadata_sha256"],
        "sources_sha256": hashes, "version": version, "frozen_candidate_threshold": cutoff,
        "excluded_prior_speakers": sorted(excluded), "dialects": DIALECTS,
        "partition": "Alternate sorted new speaker IDs. Two four-utterance PC blocks for enrollment. Reserve the first eight utterances for all speakers. Score subsequent complete disjoint blocks of four utterances on both microphones.",
        "method": "Rank by the highest cosine across two references per contact. Compare the first usable probe against the best normal-level then voiced-duration times quality probe. With a runner-up probe, require the same leader alone or also the frozen mean score and margin. No second probe retains the primary decision.",
        "limits": "Different devices at 1 m and 3 m. Repeated blocks per speaker are not independent people. Pre-cut utterances use the quality ordering only, without Runtime transcription or re-segmentation.",
        "quality_counts": dict(Counter(row["result"] for row in audio.values())), "audio": audio,
        **compare(enrollments, probes, audio, vectors, cutoff),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("reports", type=Path, help="Directory containing the three prior gallery reports")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = study(args.archive, args.metadata, args.reports)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
