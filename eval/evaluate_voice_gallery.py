"""Compare one- and two-reference voiceprint scoring on public audio."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite, nextafter
from pathlib import Path

import numpy as np

from calibrate_voiceprints import Trial, extract_with_outcome, manifest, zero_unknown_candidate_conflicts
from evaluate_3dspeaker_distance import ARCHIVE_MD5, assess_audio, digest, read_setups
from voice_match import unit_vector


METHODS = ("single_reference", "maximum_of_two", "normalized_average", "lower_of_two")


@dataclass(frozen=True)
class Probe:
    key: str
    speaker: str
    split: str
    group: str
    distance_cm: int | None


def rank(vectors, gallery, probe):
    rows = {}
    for contact, pair in gallery.items():
        left, right = (unit_vector(vectors[name]) for name in pair)
        center = left + right
        norm = np.linalg.norm(center)
        if norm <= 0:
            raise ValueError("Two enrollment vectors cannot form a normalized average.")
        first, second = (float(np.clip(ref @ probe, -1.0, 1.0)) for ref in (left, right))
        rows[contact] = (first, max(first, second), float(np.clip(center @ probe / norm, -1.0, 1.0)), min(first, second))
    return {method: sorted(((contact, scores[index]) for contact, scores in rows.items()), key=lambda pair: (-pair[1], pair[0]))[:2]
            for index, method in enumerate(METHODS)}


def candidate_rows(trials, score_floor, gap_floor):
    return [row for row in trials if row.score is not None and row.score >= score_floor and row.gap >= gap_floor]


def train_threshold(trials):
    false = [row for row in trials if row.score is not None and not row.leader_is_correct]
    gaps = sorted({nextafter(0, 1), *(nextafter(row.gap, 2) for row in false)})
    choices = []
    for gap in gaps:
        impostors = [row.score for row in false if row.gap >= gap]
        floor = nextafter(max(impostors), 2) if impostors else -1.0
        selected = candidate_rows(trials, floor, gap)
        if selected and floor <= 1 and gap <= 2:
            choices.append((len(selected), floor, gap))
    if not choices:
        return None
    _, floor, gap = max(choices)
    return {"score": floor, "margin": gap}


def counts(trials, threshold):
    candidates = candidate_rows(trials, threshold["score"], threshold["margin"]) if threshold is not None else []
    return {
        "known_total": sum(row.known for row in trials),
        "unknown_total": sum(not row.known for row in trials),
        "known_quality_rejected": sum(row.known and row.score is None for row in trials),
        "unknown_quality_rejected": sum(not row.known and row.score is None for row in trials),
        "known_first": sum(row.leader_is_correct for row in trials),
        "correct_candidates": sum(row.leader_is_correct for row in candidates),
        "wrong_known_candidates": sum(row.known and not row.leader_is_correct for row in candidates),
        "unknown_candidates": sum(not row.known for row in candidates),
    }


def evaluate_methods(trials):
    results = {}
    for method, splits in trials.items():
        calibration, validation = splits["calibration"], splits["validation"]
        threshold = train_threshold(calibration)
        results[method] = {
            "calibration_threshold": threshold,
            "calibration": counts(calibration, threshold),
            "validation": counts(validation, threshold),
            "validation_conflicts": zero_unknown_candidate_conflicts(validation),
            "validation_by_condition": {group: counts([row for row in validation if row.device == group], threshold)
                                        for group in sorted({row.device for row in validation})},
        }
    return results


def compare(enrollment, probes, results, vectors):
    unknown = {split: {probe.speaker for probe in probes if probe.split == split and probe.speaker not in enrollment}
               for split in ("calibration", "validation")}
    if not all(unknown.values()) or unknown["calibration"] & unknown["validation"]:
        raise ValueError("Calibration and validation require separate unknown speakers.")
    gallery = {speaker: pair for speaker, pair in enrollment.items() if len(pair) == 2 and all(name in vectors for name in pair)}
    if len(gallery) < 2:
        raise ValueError("Fewer than two people have two qualified enrollments.")
    trials = {method: {"calibration": [], "validation": []} for method in METHODS}
    details = []
    unavailable = Counter()
    for probe in probes:
        known = probe.speaker in enrollment
        if known and probe.speaker not in gallery:
            unavailable[probe.split] += 1
            continue
        rankings = rank(vectors, gallery, unit_vector(vectors[probe.key])) if probe.key in vectors else {}
        detail = dict(recording=probe.key, speaker=probe.speaker, split=probe.split, group=probe.group, distance_cm=probe.distance_cm,
                      known=known, quality=results[probe.key]["result"], scores={})
        for method in METHODS:
            leader, score, gap = None, None, None
            if method in rankings:
                (leader, score), (_, runner_up) = rankings[method]
                gap = score - runner_up
            trial = Trial(known, leader == probe.speaker, score, gap, probe.distance_cm, session=probe.key, device=probe.group)
            trials[method][probe.split].append(trial)
            detail["scores"][method] = dict(leader=leader, score=score, margin=gap)
        details.append(detail)
    return {
        "planned_enrollments": enrollment, "qualified_gallery": gallery,
        "missing_double_enrollment_probes": dict(unavailable), "methods": evaluate_methods(trials), "probes": details,
    }


def compare_with_shared_thresholds(setups):
    trials = {method: {"calibration": [], "validation": []} for method in METHODS}
    for setup, result in setups.items():
        for probe in result["probes"]:
            for method, score in probe["scores"].items():
                trials[method][probe["split"]].append(scored_trial(probe, score, f"{setup}/{probe['group']}"))
    return evaluate_methods(trials)


def scored_trial(probe, score, group):
    return Trial(probe["known"], score["leader"] == probe["speaker"], score["score"], score["margin"],
                 probe["distance_cm"], device=group, session=probe["recording"])


def report_setups(report):
    return {**report["3d_speaker"]["setups"], "smiip-tv": report["smiip_tv"]["results"]}


def audio_fingerprints(sources):
    return {name: (row.get("source_sha256"), row["wav_sha256"]) for name, row in sources.items()}


def validate_baseline_audio(before, after):
    if any(before[field] != after[field] for field in ("scope", "partition", "methods")):
        raise ValueError("基线和复测必须使用同一种公开语料诊断口径。")
    for corpus, provenance in (("3d_speaker", ("source_md5", "metadata_sha256")), ("smiip_tv", ("manifest_sha256",))):
        old, new = before[corpus], after[corpus]
        if any(old[field] != new[field] for field in provenance) or audio_fingerprints(old["sources"]) != audio_fingerprints(new["sources"]):
            raise ValueError("基线和复测必须使用同一份已核验的原始录音、标准 WAV 和分组清单。")


def probe_sessions(setup_name, setup):
    sessions = {}
    for probe in setup["probes"]:
        media = None if setup_name == "smiip-tv" else probe["recording"]
        identity = (probe["speaker"], probe["split"], probe["group"], probe["distance_cm"], media)
        if identity in sessions:
            raise ValueError("基线或复测包含重复的比对场次。")
        sessions[identity] = probe
    return sessions


def summarize_frozen(setup, method, threshold):
    result = {}
    for split in ("calibration", "validation"):
        trials = [scored_trial(probe, probe["scores"][method], probe["group"])
                  for probe in setup["probes"] if probe["split"] == split]
        summary = counts(trials, threshold)
        unavailable = setup["missing_double_enrollment_probes"].get(split, 0)
        summary["known_without_two_enrollments"] = unavailable
        summary["known_planned_total"] = summary["known_total"] + unavailable
        result[split] = summary
    return result


def replay_baseline(baseline_path, report):
    raw = baseline_path.read_bytes()
    baseline = json.loads(raw)
    validate_baseline_audio(baseline, report)
    thresholds = {method: baseline["shared_thresholds"][method]["calibration_threshold"] for method in METHODS}
    for threshold in thresholds.values():
        if threshold is not None and (not isinstance(threshold, dict) or threshold.keys() != {"score", "margin"}
                                      or not all(type(v) in (float, int) and isfinite(v) for v in threshold.values())
                                      or not -1 <= threshold["score"] <= 1 or not 0 <= threshold["margin"] <= 2):
            raise ValueError("基线的相似度或领先分差阈值无效。")
    previous, current = report_setups(baseline), report_setups(report)
    if previous.keys() != current.keys():
        raise ValueError("基线和复测必须覆盖相同的设备和跨天分组。")
    comparisons = {}
    for name, new in current.items():
        old = previous[name]
        if old["planned_enrollments"] != new["planned_enrollments"]:
            raise ValueError("基线和复测必须使用同一组初始登记录音。")
        old_gallery, new_gallery = old["qualified_gallery"], new["qualified_gallery"]
        old_sessions, new_sessions = probe_sessions(name, old), probe_sessions(name, new)
        shared = old_sessions.keys() & new_sessions.keys()
        if any(old_sessions[key]["known"] != new_sessions[key]["known"] for key in shared):
            raise ValueError("基线和复测不能更改比对场次的已知身份分组。")
        lost, gained = old_gallery.keys() - new_gallery.keys(), new_gallery.keys() - old_gallery.keys()
        if any(key[0] not in lost for key in old_sessions.keys() - shared) or any(
                key[0] not in gained for key in new_sessions.keys() - shared):
            raise ValueError("只有登记库失去或增加参考的已知人物才能改变已评分场次。")
        for split in ("calibration", "validation"):
            old_total = sum(key[1] == split for key in old_sessions) + old["missing_double_enrollment_probes"].get(split, 0)
            new_total = sum(key[1] == split for key in new_sessions) + new["missing_double_enrollment_probes"].get(split, 0)
            if old_total != new_total:
                raise ValueError("基线和复测的计划试验总数不同。")
        comparisons[name] = {
            "gallery_unchanged": old_gallery == new_gallery,
            "eligible_probe_sessions_unchanged": old_sessions.keys() == new_sessions.keys(),
            "reference_speakers_before": len(old_gallery),
            "reference_speakers_after": len(new_gallery),
            "speakers_without_qualified_references": sorted(lost),
            "sessions_with_changed_probe_audio": sum(old_sessions[key]["recording"] != new_sessions[key]["recording"] for key in shared),
            "methods": {method: {"threshold": threshold, "before": summarize_frozen(old, method, threshold),
                                 "after": summarize_frozen(new, method, threshold)}
                        for method, threshold in thresholds.items()},
        }
    return {"baseline_sha256": sha256(raw).hexdigest(), "inference_configuration_before": baseline["smiip_tv"]["version"],
            "inference_configuration_after": report["smiip_tv"]["version"], "setups": comparisons}


def distance_study(archive, metadata):
    if digest(archive, "md5") != ARCHIVE_MD5:
        raise ValueError("The test archive does not match the published MD5.")
    setups = read_setups(metadata, utterance_count=4)
    plans, clips = {}, set()
    for setup, people in setups.items():
        enrollment, probes = {}, []
        for index, (speaker, utterances) in enumerate(people.items()):
            known = index % 2 == 0
            if known:
                references = [utterances[0][0], utterances[1][0]]
                enrollment[speaker] = [clip.name for clip in references]
                clips.update(references)
            for number, placements in enumerate(utterances[2:]):
                split_index = number if known else (index // 2) % 2
                split = ("calibration", "validation")[split_index]
                for clip in placements:
                    probes.append(Probe(clip.name, speaker, split, f"{clip.device}/{clip.distance_cm}cm", clip.distance_cm))
                    clips.add(clip)
        plans[setup] = (enrollment, probes)
    results, vectors, version = assess_audio(archive, clips)
    return {"source_md5": ARCHIVE_MD5, "metadata_sha256": digest(metadata, "sha256"), "version": version,
            "assessed_clips": len(results), "accepted_clips": len(vectors),
            "setups": {name: compare(*plan, results, vectors) for name, plan in plans.items()},
            "sources": results}


def date_study(manifest_path):
    cases, _, raw = manifest(manifest_path, diagnostic=True)
    root = manifest_path.resolve().parent
    latest_enrollment = max(case.capture_day for case in cases if case.split == "enrollment")
    probe_days = {(case.speaker, case.capture_day, case.split) for case in cases if case.split != "enrollment"}
    if any(day <= latest_enrollment for _, day, _ in probe_days) or len({(speaker, day) for speaker, day, _ in probe_days}) != len(probe_days):
        raise ValueError("Date study probes must be later than enrollment and use separate days across splits.")
    results, vectors, versions = {}, {}, set()
    enrollment, probes = {}, []
    for case in cases:
        if not case.clips:
            raise ValueError("The date study requires the public manifest's isolated WAV clips.")
        names = [path.relative_to(root).as_posix() for path in case.clips]
        for name, path in zip(names, case.clips, strict=True):
            if name in results:
                raise ValueError("The date study cannot use the same clip twice.")
            wav = path.read_bytes()
            assessment = extract_with_outcome(wav)
            results[name] = {"result": assessment.rejection or "accepted", "wav_sha256": sha256(wav).hexdigest()}
            versions.add(assessment.version)
            if assessment.embedding is not None:
                vectors[name] = assessment.embedding
        if case.split == "enrollment":
            if case.speaker in enrollment:
                raise ValueError("The date study expects one initial enrollment session per person.")
            enrollment[case.speaker] = names[:2]
        else:
            probe = next((name for name in names if name in vectors), names[0])
            probes.append(Probe(probe, case.speaker, case.split, f"day-{case.capture_day}", case.distance_cm))
    if len(versions) != 1:
        raise ValueError("Inference configuration changed during the date study.")
    return {"manifest_sha256": sha256(raw).hexdigest(), "version": versions.pop(), "assessed_clips": len(results),
            "accepted_clips": len(vectors), "results": compare(enrollment, probes, results, vectors), "sources": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("smiip", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, help="按基线公开诊断报告的原始门槛复测，并列出登记库覆盖变化")
    args = parser.parse_args()
    distance = distance_study(args.archive, args.metadata)
    dates = date_study(args.smiip)
    if distance["version"] != dates["version"]:
        raise ValueError("The studies used different inference configurations.")
    shared = compare_with_shared_thresholds({**distance["setups"], "smiip-tv": dates["results"]})
    report = {"scope": "public audio diagnostic",
              "methods": dict(single_reference="first near utterance",maximum_of_two="current per-contact maximum",
                              normalized_average="cosine against the normalized mean",
                              lower_of_two="smaller of the two cosine similarities"),
              "partition": {"distance":"First two different near utterances are enrollment. Third and fourth are held-out probe utterances. Alternate speakers are unknown and alternate unknown identities go to separate folds.",
                            "days":"Manifest enrollment stays fixed. Calibration and validation use distinct later dates and different unknown identities. First quality-qualified clip per probe session.",
                            "comparison":"All scoring methods use the same people with two qualified references. Candidate limits are fitted on calibration with zero observed incorrect candidates, choosing the most known correct candidates. Validation never changes these limits."},
              "3d_speaker": distance, "smiip_tv": dates, "shared_thresholds": shared}
    if args.baseline:
        report["frozen_threshold_comparison"] = replay_baseline(args.baseline, report)
    args.output.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')


if __name__ == "__main__":
    main()
