"""Evaluate frozen voiceprint thresholds on previously unused 3D-Speaker laptop recordings."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from calibrate_voiceprints import Trial
from evaluate_3dspeaker_distance import ARCHIVE_MD5, DATASET, Clip, assess_audio, digest, read_setups
from evaluate_voice_gallery import METHODS, audio_fingerprints, counts, rank, validate_baseline_audio
from voice_match import unit_vector
from voiceprint import MIN_SAMPLE_MS


MICROPHONES = (("PC", "0.8M"), ("ARRAY-CH1", "2M"), ("IPHONE", "4M"))


def expanded_references(previous, source, probe_speakers):
    validate_baseline_audio(previous, source)
    audio = source["3d_speaker"]["sources"]
    references = {}
    for _, setup in sorted(source["3d_speaker"]["setups"].items()):
        for speaker, pair in sorted(setup["qualified_gallery"].items()):
            if speaker in probe_speakers or len(pair) != 2:
                raise ValueError("Each added contact needs two references and must be absent from the probe speakers.")
            clips = [Clip(name, audio[name]["speaker"], audio[name]["utterance"],
                          audio[name]["device"], audio[name]["distance_cm"]) for name in pair]
            if any(clip.speaker != speaker for clip in clips) or clips[0].utterance == clips[1].utterance:
                raise ValueError("Added references must be two distinct utterances of the same contact.")
            references.setdefault(speaker, clips)
    if not references:
        raise ValueError("The expanded gallery needs separate reference contacts.")
    return references


def score_gallery(probes, enrolled, gallery, results, vectors, thresholds):
    coverage = defaultdict(Counter)
    trials = {method: defaultdict(list) for method in METHODS}
    details = []
    for clip in probes:
        group = f"{clip.device}/{clip.distance_cm}cm"
        known = clip.speaker in enrolled
        assessment = results[clip.name]["result"]
        coverage[group][assessment] += 1
        if known and clip.speaker not in gallery:
            coverage[group]["missing_enrollment_probes"] += 1
            continue
        rankings = rank(vectors, gallery, unit_vector(vectors[clip.name])) if clip.name in vectors and len(gallery) >= 2 else {}
        results_by_method = {}
        for method in METHODS if len(gallery) >= 2 else ():
            if method in rankings:
                (leader, score), (_, runner_up) = rankings[method]
                margin = score - runner_up
            else:
                leader = score = margin = None
            trials[method][group].append(Trial(known, leader == clip.speaker, score, margin, clip.distance_cm))
            results_by_method[method] = {"leader": leader, "score": score, "margin": margin}
        details.append({"recording": clip.name, "speaker": clip.speaker, "condition": group,
                        "known": known, "quality": assessment, "scores": results_by_method})
    methods = {method: {"frozen_threshold": thresholds[method], "by_microphone": {
        group: counts(rows, thresholds[method]) for group, rows in groups.items()}} for method, groups in trials.items()}
    return dict(coverage), methods, details


def study(archive, metadata, prior_report, expanded_gallery_source=None):
    prior_bytes = prior_report.read_bytes()
    prior = json.loads(prior_bytes)
    if digest(archive, "md5") != ARCHIVE_MD5:
        raise ValueError("The archive does not match the publisher's test archive.")
    if digest(metadata, "sha256") != prior["3d_speaker"]["metadata_sha256"]:
        raise ValueError("The test metadata differs from the threshold source report.")
    thresholds = {method: prior["shared_thresholds"][method]["calibration_threshold"] for method in METHODS}
    if any(not threshold or not all(isfinite(threshold[key]) for key in ("score", "margin")) for threshold in thresholds.values()):
        raise ValueError("Each scoring method requires a frozen threshold.")
    prior_people = {source["speaker"] for source in prior["3d_speaker"]["sources"].values()}
    placements = read_setups(metadata, utterance_count=5, microphone_setups={"laptop": MICROPHONES},
                             keep_all_utterances=True)["laptop"]
    people = {speaker: rows for speaker, rows in placements.items() if speaker not in prior_people}
    if len(people) < 4:
        raise ValueError("Too few previously unused speakers with all three microphone placements.")
    enrolled = set(list(people)[::2])
    references = {speaker: [row[0] for row in people[speaker][:-2][:5]] for speaker in sorted(enrolled)}
    probes = [clip for utterances in people.values() for row in utterances[-2:] for clip in row]
    clips = set(probes) | {clip for rows in references.values() for clip in rows}
    expected_configuration = tuple(prior["3d_speaker"]["version"])
    if expanded_gallery_source is not None:
        expanded_bytes = expanded_gallery_source.read_bytes()
        source = json.loads(expanded_bytes)
        additions = expanded_references(prior, source, people.keys())
        added_clips = {clip for pair in additions.values() for clip in pair}
        clips.update(added_clips)
        expected_configuration = tuple(source["3d_speaker"]["version"])
    results, vectors, configuration = assess_audio(archive, clips)
    if configuration != expected_configuration:
        raise ValueError("The inference configuration differs from the reference source report.")
    if any(results[name]["duration_ms"] < MIN_SAMPLE_MS for name in vectors):
        raise ValueError("The inference service accepted a clip below Recorder's minimum sample duration.")
    accepted = {speaker: [clip.name for clip in rows if clip.name in vectors] for speaker, rows in references.items()}
    gallery = {speaker: names[:2] for speaker, names in accepted.items() if len(names) >= 2}
    coverage, methods, details = score_gallery(probes, enrolled, gallery, results, vectors, thresholds)
    report = {
        "scope": "held-out public speech diagnostic",
        "source": DATASET,
        "source_archive_md5": ARCHIVE_MD5,
        "threshold_source_sha256": sha256(prior_bytes).hexdigest(),
        "inference_configuration": configuration,
        "minimum_sample_ms": MIN_SAMPLE_MS,
        "partition": "Exclude all speakers used in the prior distance report. Alternate remaining speaker IDs between enrolled and unknown, before quality checks. Reserve the final two utterances for testing on each microphone. Evaluate up to five earlier laptop utterances for enrollment, taking the first two that pass quality checks.",
        "speakers": len(people),
        "planned_enrollments": {speaker: [clip.name for clip in clips] for speaker, clips in references.items()},
        "enrollment_coverage": {
            "speakers_with_a_qualified_sample": sum(bool(names) for names in accepted.values()),
            "speakers_with_both_first_samples_qualified": sum(all(clip.name in vectors for clip in rows[:2])
                                                               for rows in references.values()),
            "speakers_with_two_qualified_samples": len(gallery),
        },
        "qualified_gallery": gallery,
        "audio_files": len(results),
        "quality_and_enrollment_coverage": coverage,
        "threshold_evaluation": "measured" if len(gallery) >= 2 else "insufficient_dual_enrollment",
        "methods": methods,
        "scores": details,
        "audio_fingerprints": results,
    }
    if expanded_gallery_source is not None:
        new_audio = {clip.name: results[clip.name] for clip in added_clips}
        old_audio = {name: source["3d_speaker"]["sources"][name] for name in new_audio}
        if audio_fingerprints(new_audio) != audio_fingerprints(old_audio) or not new_audio.keys() <= vectors.keys():
            raise ValueError("Added reference audio or quality differs from the verified source.")
        if len(gallery) < 2:
            raise ValueError("Expansion comparison requires at least two qualified original contacts.")
        sources = {speaker: [clip.name for clip in pair] for speaker, pair in sorted(additions.items())}
        stages = []
        for size in sorted({min(4, len(sources)), len(sources)}):
            extra = dict(list(sources.items())[:size])
            _, expanded_methods, expanded_scores = score_gallery(probes, enrolled, gallery | extra, results, vectors, thresholds)
            stages.append({"contact_count": len(gallery) + size, "added_references": extra,
                           "methods": expanded_methods, "scores": expanded_scores})
        report["gallery_expansion"] = {"reference_source_sha256": sha256(expanded_bytes).hexdigest(),
                                       "initial_contact_count": len(gallery), "stages": stages}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("prior_report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expanded-gallery-source", type=Path, help="用当前诊断报告中通过质检的其他联系人扩充固定留出组的登记库")
    args = parser.parse_args()
    evidence = study(args.archive, args.metadata, args.prior_report, args.expanded_gallery_source)
    args.output.write_text(json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
