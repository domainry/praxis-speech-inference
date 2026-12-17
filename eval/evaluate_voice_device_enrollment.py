"""Compare a second automatic registration on the original and subsequent microphones."""

import argparse
from collections import Counter
import json
from pathlib import Path

from calibrate_voiceprints import MAX_CLIPS
from evaluate_3dspeaker_distance import ARCHIVE_MD5, DATASET, assess_audio, digest, read_setups
from evaluate_voice_probe_confirmation import score_probe
from evaluate_voice_selection_holdout import DIALECTS, METHOD, PLACEMENTS, quality_order
from voice_match import cosine_scores


HOLDOUT = (("PC", "0.2M"), ("ANDROID", "1.5M"), ("RP", "3.5M"))
POLICIES = ("one_pc", "two_pc", "pc_and_target", "pc_and_other", "same_utterance_control")


def plan(people, *, independent):
    # Reserve eight synchronous utterances, including all parallel microphone
    # copies, even for the unknown people. Only the second registration varies.
    blocks, probes = {}, []
    for index, (speaker, rows) in enumerate(sorted(people.items())):
        if len(rows) <= 2 * MAX_CLIPS or any(len(group) != 3 for group in rows):
            raise ValueError("Incomplete recording group.")
        if len({group[0].utterance for group in rows}) != len(rows) or any(
                clip.speaker != speaker or clip.utterance != group[0].utterance for group in rows for clip in group):
            raise ValueError("Duplicate or misaligned speaker utterance.")
        if index % 2 == 0:
            blocks[speaker] = ([group[0] for group in rows[:MAX_CLIPS]], rows[MAX_CLIPS:2 * MAX_CLIPS])
        if independent:
            # Exactly one trial per speaker, including those with 2-3 remaining utterances.
            probes.append((speaker, rows[2 * MAX_CLIPS:3 * MAX_CLIPS]))
        else:
            for begin in range(2 * MAX_CLIPS, len(rows) - MAX_CLIPS + 1, MAX_CLIPS):
                probes.append((speaker, rows[begin:begin + MAX_CLIPS]))
    if len(blocks) < 2 or len(people) == len(blocks):
        raise ValueError("Expected two contacts and at least one unknown speaker.")
    return blocks, probes


def inputs(metadata, previous):
    people = read_setups(metadata, 3 * MAX_CLIPS, {"original": PLACEMENTS}, keep_all_utterances=True,
                         dialects=DIALECTS)["original"]
    old = set(previous["excluded_prior_speakers"])
    seen = {row["speaker"] for row in previous["paired_trials"]}
    original = {s: rows for s, rows in people.items() if s not in old}
    if set(original) != seen:
        raise ValueError("Original speaker cohort changed.")
    pool = read_setups(metadata, 2 * MAX_CLIPS + 1, {"new": HOLDOUT}, keep_all_utterances=True, dialects=None)["new"]
    new = {s: rows for s, rows in pool.items() if s not in old | seen}
    return {"original": plan(original, independent=False), "independent": plan(new, independent=True)}


def selected_clips(plans):
    clips = set()
    for blocks, probes in plans.values():
        for first, second in blocks.values():
            clips.update(first)
            clips.update(clip for group in second for clip in group)
        clips.update(clip for _, groups in probes for group in groups for clip in group[1:])
    return clips


def pick(clips, audio):
    order = quality_order([clip.name for clip in clips], audio)
    return order[0] if order else None


def galleries(blocks, audio, target):
    results = {policy: {} for policy in POLICIES}
    for speaker, (first, second) in blocks.items():
        original = pick(first, audio)
        if original is None:
            continue
        selected = [pick([row[index] for row in second], audio) for index in range(3)]
        desktop = selected[0]
        # For the control, replace only the exact same utterance when its
        # simultaneous target recording passed. Otherwise keep the PC copy.
        same = next((row[target].name for row in second if row[0].name == desktop
                     and audio[row[target].name]["result"] == "accepted"), desktop)
        for policy, extra in (("one_pc", None), ("two_pc", desktop),
                              ("pc_and_target", selected[target]), ("pc_and_other", selected[3 - target]),
                              ("same_utterance_control", same)):
            results[policy][speaker] = [original, extra] if extra else [original]
    if len(results["one_pc"]) < 2:
        raise ValueError("At least two contacts need an initial PC enrollment.")
    return results


def decision(name, gallery, vectors, cutoff):
    if name is None:
        return {**score_probe("unavailable", None, cutoff), "single_source_lead": False}
    entries = [(speaker, ref) for speaker, refs in gallery.items() for ref in refs]
    scores = cosine_scores({"version": 1, "probe": vectors[name],
                            "references": [vectors[ref] for _, ref in entries]})["scores"]
    leaders = {}
    for (speaker, _), score in zip(entries, scores, strict=True):
        leaders[speaker] = max(score, leaders.get(speaker, -1.0))
    ranking = sorted(leaders.items(), key=lambda item: (-item[1], item[0]))[:2]
    (leader, best), (_, runner) = ranking
    # The two enrollment blocks contain disjoint utterances. Collapse repeated
    # sources before asking whether another recording also beats the runner-up.
    sources = {ref for who, ref in entries if who == leader}
    ahead = {ref for (who, ref), score in zip(entries, scores, strict=True) if who == leader and score > runner}
    return {**score_probe("accepted", ranking, cutoff),
            "single_source_lead": best > runner and len(sources) > 1 and len(ahead) == 1}


def outcome(row, policy):
    score = row["results"][policy]
    if not score["candidate"]:
        return "below_cutoffs" if score["score"] is not None else "quality_rejected"
    return "correct" if score["leader"] == row["speaker"] else "wrong"


def summarize(trials, gallery):
    summary = {}
    for policy, contacts in gallery.items():
        stats = {"contacts": len(contacts), "second_enrolled": sum(len(names) == 2 for names in contacts.values())}
        for known, group in ((True, "known"), (False, "unknown")):
            rows = [row for row in trials if row["known"] == known]
            counts = Counter(outcome(row, policy) for row in rows)
            errors = {row["speaker"] for row in rows if outcome(row, policy) == "wrong"}
            flagged = [row for row in rows if row["results"][policy]["single_source_lead"]]
            stats[group] = {
                "trials": len(rows), "speakers": len({row["speaker"] for row in rows}),
                "top_correct": sum(row["results"][policy]["leader"] == row["speaker"] for row in rows),
                "single_source_lead": len(flagged),
                "single_source_top_correct": sum(row["results"][policy]["leader"] == row["speaker"] for row in flagged),
                "correct": counts["correct"], "wrong": counts["wrong"], "speakers_with_errors": len(errors),
                "quality_rejected": counts["quality_rejected"], "below_cutoffs": counts["below_cutoffs"],
            }
        summary[policy] = stats
    return summary


def check_original(row, previous):
    if row["probe"] != next(iter(previous["quality_order"]), None):
        raise ValueError("The original automatic probe changed.")
    if row["probe"] is None:
        return
    current = row["results"]["two_pc"]
    old = previous["scores"][row["probe"]]
    if (current["leader"] != old["leader"] or current["candidate"] != old["candidate"]
            or any(abs(current[key] - old[key]) > 1e-12 for key in ("score", "margin"))):
        raise ValueError("The original two-PC decision changed.")


def compare(blocks, probes, audio, vectors, cutoff, previous=None):
    result = {"summary": {}, "views": {}}
    if previous is not None and len(previous["paired_trials"]) != len(probes):
        raise ValueError("Original trial count changed.")
    for target in (1, 2):
        mic = probes[0][1][0][target]
        key = f"{mic.device}/{mic.distance_cm}cm"
        gallery = galleries(blocks, audio, target)
        if previous is not None and gallery["two_pc"] != previous["qualified_gallery"]:
            raise ValueError("Original enrollment changed.")
        trials, omitted = [], Counter()
        for index, (speaker, groups) in enumerate(probes):
            if speaker in blocks and speaker not in gallery["one_pc"]:
                omitted[speaker] += 1
                continue
            clips = [group[target] for group in groups]
            probe = pick(clips, audio)
            row = {"speaker": speaker, "known": speaker in blocks, "clips": [clip.name for clip in clips],
                   "probe": probe, "results": {policy: decision(probe, contacts, vectors, cutoff)
                                               for policy, contacts in gallery.items()}}
            if previous is not None:
                prior = previous["paired_trials"][index]
                if prior["speaker"] != speaker or row["clips"] != prior["views"][key]["clips"]:
                    raise ValueError("The original paired trial changed.")
                check_original(row, prior["views"][key])
            trials.append(row)
        result["summary"][key] = summarize(trials, gallery)
        result["views"][key] = {
            "gallery": gallery, "trials": trials, "omitted_trials_no_initial_enrollment": dict(omitted),
            "matched_utterance_replacements": sum(names != gallery["two_pc"][s]
                                                   for s, names in gallery["same_utterance_control"].items()),
        }
    return result


def check_reselection(baseline, audio, version, previous_sha, cutoff):
    if (baseline["previous_sha256"] != previous_sha or baseline["candidate_cutoffs"] != cutoff
            or baseline["version"][:2] != list(version[:2])):
        raise ValueError("Reselection requires the same holdout, cutoffs and embedding model.")
    old = baseline["audio"]
    fixed = ("speaker", "utterance", "device", "distance_cm", "source_sha256", "wav_sha256", "duration_ms")
    if old.keys() != audio.keys() or any(old[k][field] != row[field] for k, row in audio.items() for field in fixed):
        raise ValueError("Reselection requires identical speakers, devices and audio.")
    return {"previous_version": baseline["version"], "changed_quality_results": sum(old[k] != v for k, v in audio.items())}


def study(archive, metadata, reports, *, reselect_from=None):
    previous_file = reports / "quality-ordered-holdout.json"
    source = reports / "two-reference-diagnostic.json"
    previous = json.loads(previous_file.read_bytes())
    cutoff = previous["frozen_candidate_threshold"]
    if (digest(archive, "md5") != ARCHIVE_MD5 or previous["archive_md5"] != ARCHIVE_MD5
            or digest(metadata, "sha256") != previous["metadata_sha256"]
            or digest(source, "sha256") != previous["sources_sha256"][source.name]
            or json.loads(source.read_bytes())["shared_thresholds"][METHOD]["calibration_threshold"] != cutoff):
        raise ValueError("Archive, metadata or threshold provenance changed.")
    plans = inputs(metadata, previous)
    clips = selected_clips(plans)
    audio, vectors, version = assess_audio(archive, clips, include_weights=True)
    previous_sha = digest(previous_file, "sha256")
    reselection = None
    if reselect_from:
        baseline = json.loads(reselect_from.read_bytes())
        reselection = check_reselection(baseline, audio, version, previous_sha, cutoff)
        reselection["baseline_sha256"] = digest(reselect_from, "sha256")
    elif list(version) != previous["version"] or any(audio.get(k) != v for k, v in previous["audio"].items()):
        raise ValueError("Model, audio or quality results changed from the original evaluation.")
    if len({row["wav_sha256"] for row in audio.values()}) != len(clips):
        raise ValueError("Repeated WAV in evaluation.")
    return {
        "source": DATASET, "archive_md5": ARCHIVE_MD5, "metadata_sha256": previous["metadata_sha256"],
        "previous_sha256": previous_sha, "version": version, "candidate_cutoffs": cutoff,
        "reselection": reselection,
        "partitions": "Sorted alternating registered and unknown speakers. Reserve eight utterances. Original cohort uses complete disjoint four-utterance trials. Independent cohort uses one trial of up to four new utterances per person.",
        "policies": "Auto-select one PC sample from the first four utterances. Compare no extra enrollment with a second enrollment selected from the next four on the PC, target or other mic. A missing second enrollment leaves the first alone. The same-utterance control changes the second PC microphone only when its synchronous target copy passes quality.",
        "limits": "Public pre-segmented speech. No calendar-day separation. Device and distance co-vary. Offline diagnostics only, no saved embeddings or configured thresholds.",
        "quality_counts": dict(Counter(row["result"] for row in audio.values())), "audio": audio,
        **{key: compare(blocks, probes, audio, vectors, cutoff, previous if key == "original" and not reselection else None)
           for key, (blocks, probes) in plans.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reselect-from", type=Path, help="Reapply current quality rules to a prior device enrollment study.")
    args = parser.parse_args()
    if args.reselect_from and args.output.resolve() == args.reselect_from.resolve():
        parser.error("Choose a new output file to retain the baseline.")
    result = study(args.archive, args.metadata, args.reports, reselect_from=args.reselect_from)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    for name in ("original", "independent"):
        print(name, json.dumps(result[name]["summary"]))


if __name__ == "__main__":
    main()
