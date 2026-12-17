"""Compare independent voice probes with thresholds frozen by the gallery diagnostic."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from calibrate_voiceprints import extract_with_outcome, manifest
from evaluate_3dspeaker_distance import ARCHIVE_MD5, assess_audio, digest, read_setups
from evaluate_voice_gallery import rank
from voice_match import unit_vector


METHODS = ("maximum_of_two", "normalized_average")


@dataclass(frozen=True)
class ProbePair:
    first: str
    second: str | None
    previous: dict


def above_threshold(score, margin, threshold):
    return score is not None and score >= threshold["score"] and margin >= threshold["margin"]


def confirmation(primary, secondary, threshold):
    if not primary["candidate"]:
        return {"candidate": False, "reason": "primary_below_threshold"}
    if secondary["score"] is None:
        return {"candidate": True, "reason": "second_unavailable"}
    if primary["leader"] != secondary["leader"]:
        return {"candidate": False, "reason": "different_leader"}
    score = (primary["score"] + secondary["score"]) / 2
    margin = (primary["margin"] + secondary["margin"]) / 2
    accepted = above_threshold(score, margin, threshold)
    return {
        "candidate": accepted, "score": score, "margin": margin,
        "reason": "paired_above_threshold" if accepted else "paired_below_threshold",
    }


def combine_probes(first, second):
    if first is None or second is None:
        return first, first, None
    mean = (first + second) / 2
    norm = np.linalg.norm(mean)
    agreement = float(np.clip(first @ second, -1.0, 1.0))
    return mean, mean / norm if norm > 1e-8 else None, agreement


def paired_decision(primary, combined, has_second):
    if not primary["candidate"]:
        return {"candidate": False, "reason": "primary_below_threshold"}
    if not has_second:
        return {"candidate": True, "reason": "second_unavailable"}
    if combined["leader"] != primary["leader"]:
        return {"candidate": False, "reason": "combined_leader_changed"}
    return {
        "candidate": combined["candidate"],
        "reason": "combined_above_threshold" if combined["candidate"] else "combined_below_threshold",
    }


def planned_pairs(metadata, previous_report):
    tests = {}
    audio = set()
    for setup, participants in read_setups(metadata, 5).items():
        previous = previous_report["setups"][setup]
        validation = {row["recording"]: row for row in previous["probes"] if row["split"] == "validation"}
        gallery = previous["qualified_gallery"]
        pairs = []
        for speaker, utterances in participants.items():
            audio.update(positions[0] for positions in utterances[:2] if positions[0].name in gallery.get(speaker, ()))
            if speaker in previous["planned_enrollments"] and speaker not in gallery:
                continue
            known = speaker in gallery
            first, second = utterances[3:5] if known else utterances[2:4]
            for earlier, later in zip(first, second, strict=True):
                before = validation.get(earlier.name)
                if before is None:
                    continue
                if (before["speaker"] != speaker or before["known"] != known or earlier.utterance == later.utterance
                        or (earlier.device, earlier.distance_cm) != (later.device, later.distance_cm)):
                    raise ValueError("A repeated sample does not match the prior held-out trial.")
                pairs.append(ProbePair(earlier.name, later.name, before))
                audio.update((earlier, later))
        if not pairs:
            raise ValueError("Independent probe comparison requires a matching held-out cohort.")
        tests[setup] = (gallery, pairs)
    return tests, audio


def date_pairs(path, previous):
    cases, _, _ = manifest(path, diagnostic=True)
    if digest(path, "sha256") != previous["manifest_sha256"]:
        raise ValueError("The cross-day manifest must match the scored reference run.")
    root = path.resolve().parent
    validation = {row["recording"]: row for row in previous["results"]["probes"] if row["split"] == "validation"}
    gallery = previous["results"]["qualified_gallery"]
    audio = {name for pair in gallery.values() for name in pair}
    pairs = []
    for case in cases:
        if case.split != "validation":
            continue
        names = [clip.relative_to(root).as_posix() for clip in case.clips]
        matched = [name for name in names if name in validation]
        if not matched:  # No scored case when this person lacks two valid enrollments.
            continue
        first, = matched
        before = validation.pop(first)
        if before["speaker"] != case.speaker or before["known"] != (case.speaker in gallery):
            raise ValueError("Cross-day probe changed its identity group.")
        sources = previous["sources"]
        alternatives = [name for name in names if name != first and sources[name]["wav_sha256"] != sources[first]["wav_sha256"]]
        second = next((name for name in alternatives if sources[name]["result"] == "accepted"),
                      alternatives[0] if alternatives else None)
        pairs.append(ProbePair(first, second, before))
        audio.add(first)
        if second:
            audio.add(second)
    if validation or not pairs:
        raise ValueError("The cross-day plan does not account for every scored validation session.")
    results, vectors = {}, {}
    for name in sorted(audio):
        path = root / name
        wav = path.read_bytes()
        if digest(path, "sha256") != previous["sources"][name]["wav_sha256"]:
            raise ValueError("Cross-day WAV changed since the public reference run.")
        measured = extract_with_outcome(wav)
        result = measured.rejection or "accepted"
        if list(measured.version) != previous["version"] or result != previous["sources"][name]["result"]:
            raise ValueError("Cross-day model configuration or quality outcome changed.")
        results[name] = {"result": result, "wav_sha256": previous["sources"][name]["wav_sha256"]}
        if measured.embedding is not None:
            vectors[name] = measured.embedding
    return gallery, pairs, results, vectors


def score_probe(quality, ranking, threshold):
    if ranking is None:
        return {"quality": quality, "leader": None, "score": None, "margin": None, "candidate": False}
    (leader, score), (_, runner_up) = ranking
    margin = score - runner_up
    return {"quality": quality, "leader": leader, "score": score, "margin": margin,
            "candidate": above_threshold(score, margin, threshold)}


def compare(gallery, pairs, results, vectors, thresholds, compare_fusion=False):
    summary = {method: Counter() for method in METHODS}
    details = []
    for pair in pairs:
        first, second = pair.first, pair.second
        speaker = pair.previous["speaker"]
        known = speaker in gallery
        row = dict(speaker=speaker, known=known, group=pair.previous["group"],
                   recordings=[first, second], methods={})
        probes = [unit_vector(vectors[name]) if name in vectors else None for name in row["recordings"]]
        rankings = [rank(vectors, gallery, probe) if probe is not None else {} for probe in probes]
        if compare_fusion:
            mean, centroid, agreement = combine_probes(*probes)
            mean_rank = rank(vectors, gallery, mean) if mean is not None else {}
            centroid_rank = rank(vectors, gallery, centroid) if centroid is not None else {}
            row["independent_probe_cosine"] = agreement
        for method in METHODS:
            threshold = thresholds[method]
            primary, secondary = (score_probe(results[name]["result"] if name is not None else "no_independent_probe",
                                              result.get(method), threshold)
                                  for name, result in zip(row["recordings"], rankings, strict=True))
            original = pair.previous["scores"][method]
            if any(original[field] != primary[field] for field in ("leader", "score", "margin")):
                raise ValueError("Primary probe scores changed since the gallery diagnostic.")
            agrees = primary["leader"] is not None and primary["leader"] == secondary["leader"]
            both = primary["candidate"] and secondary["candidate"] and agrees
            average = confirmation(primary, secondary, threshold)
            observation = summary[method]
            observation["known_trials" if known else "unknown_trials"] += 1
            if compare_fusion and probes[1] is not None:
                observation["second_qualified_known" if known else "second_qualified_unknown"] += 1
            comparison = dict(primary=primary, secondary=secondary, both_candidates=both,
                              agreeing_leaders=agrees, average_when_available=average)
            if compare_fusion:
                for key, ranking in (("fixed_reference_mean", mean_rank), ("normalized_probe_center", centroid_rank)):
                    combined = score_probe("scored", ranking.get(method), threshold)
                    decision = paired_decision(primary, combined, probes[1] is not None)
                    comparison[key] = dict(score=combined, **decision)
                    if primary["candidate"]:
                        kind = "correct" if primary["leader"] == speaker else ("wrong_known" if known else "unknown")
                        observation[f"{key}_{kind}"] += int(decision["candidate"])
            if primary["candidate"]:
                category = "correct" if primary["leader"] == speaker else ("wrong_known" if known else "unknown")
                observation[f"primary_{category}"] += 1
                observation[f"both_{category}"] += int(both)
                observation[f"average_{category}"] += int(average["candidate"])
                observation[f"{average['reason']}_{category}"] += 1
            row["methods"][method] = comparison
        details.append(row)
    return {"summary": {method: dict(counts) for method, counts in summary.items()}, "probes": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--threshold-reference", type=Path, help="沿用较早诊断的门槛，同时用 baseline 校验当前质检和固定音频")
    parser.add_argument("--smiip-manifest", type=Path, help="对同一跨天会话的不同公开发言做对照")
    parser.add_argument("--compare-fusion", action="store_true", help="比较固定登记样本的均值和先合并探测向量再排名")
    args = parser.parse_args()
    previous = json.loads(args.baseline.read_text())
    distance = previous["3d_speaker"]
    if digest(args.archive, "md5") != ARCHIVE_MD5 or distance["source_md5"] != ARCHIVE_MD5:
        parser.error("The test archive does not match the published MD5.")
    if digest(args.metadata, "sha256") != distance["metadata_sha256"]:
        parser.error("Metadata must match the gallery diagnostic.")
    threshold_source = json.loads(args.threshold_reference.read_text()) if args.threshold_reference else previous
    thresholds = {method: threshold_source["shared_thresholds"][method]["calibration_threshold"] for method in METHODS}
    if not all(thresholds.values()):
        parser.error("The gallery diagnostic must contain fitted thresholds for both methods.")
    tests, audio = planned_pairs(args.metadata, distance)
    results, vectors, version = assess_audio(args.archive, audio)
    if list(version) != distance["version"]:
        parser.error("Inference configuration changed since the gallery diagnostic.")
    for name, result in results.items():
        before = distance["sources"].get(name)
        if before and any(before[key] != result[key] for key in ("source_sha256", "wav_sha256", "result")):
            parser.error("Audio or its quality outcome changed since the gallery diagnostic.")
    groups = {setup: compare(gallery, pairs, results, vectors, thresholds, args.compare_fusion)
              for setup, (gallery, pairs) in tests.items()}
    summary = {method: dict(sum((Counter(row["summary"][method]) for row in groups.values()), Counter())) for method in METHODS}
    report = {
        "scope": "public audio diagnostic",
        "baseline_report_sha256": digest(args.baseline, "sha256"),
        "dataset_archive_md5": ARCHIVE_MD5, "fixed_thresholds": thresholds, "version": version,
        "trial_selection": "The gallery is fixed. Unknown speakers use the third and fourth utterances. Enrolled speakers use the fourth and an unused fifth utterance. Each pair uses the same device and distance.",
        "averaging_rule": "An eligible primary probe is retained when a second qualified probe is unavailable. When both probes have scores, they must rank the same contact first and the mean score and margin must satisfy the frozen thresholds.",
        "summary": summary, "groups": groups, "source_audio": results,
    }
    if args.threshold_reference:
        report["threshold_reference_sha256"] = digest(args.threshold_reference, "sha256")
    if args.compare_fusion:
        report["fusion_rule"] = ("Use the same enrollment vector for both utterances before ranking, with or without "
                                 "renormalizing the mean of the probe vectors. A candidate must already qualify on "
                                 "its first probe with the same leader. A missing second probe retains the original result.")
    if args.smiip_manifest:
        dates = previous["smiip_tv"]
        if dates["version"] != list(version):
            parser.error("The cross-day and distance model configurations differ.")
        gallery, pairs, date_audio, date_vectors = date_pairs(args.smiip_manifest, dates)
        report["cross_day"] = {"manifest_sha256": dates["manifest_sha256"], "source_audio": date_audio,
                               **compare(gallery, pairs, date_audio, date_vectors, thresholds, args.compare_fusion)}
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
