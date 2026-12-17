"""Measure Recorder voice matching across documented FFSVC2022 visits and distances."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import wave

from calibrate_voiceprints import MAX_CLIPS, MIN_SAMPLE_MS, RATE, Trial, extract_with_outcome, pack_wave, score_summary, zero_unknown_candidate_conflicts
from evaluate_voice_gallery import counts, train_threshold
from voice_match import cosine_scores
from voiceprint import MAX_SAMPLE_SECONDS


DATASET = "https://ffsvc.github.io/dataset/"
ARCHIVE_RECORD = "https://zenodo.org/records/6466068"
ARCHIVE_BYTES = 8648134878
ARCHIVE_MD5 = "e7fb015c5c6389da21d8966ce549e59f"
METADATA_MD5 = "8ad1bdc99529e85be5ed453873a670e2"
TRIALS_MD5 = "de0a22b157c3f5173a58b2bbc2ee0cab"
CLIP_NAME = re.compile(r"ffsvc22_dev_\d{6}\.wav")
PLACEMENT = re.compile(r"\d+(PAD|I)(?:L|R|-)?([0-9.]+)M")


@dataclass(frozen=True)
class Clip:
    speaker: str
    visit: str
    device: str
    distance_cm: int
    placement: str
    utterance: str


def digest(path, algorithm):
    with path.open("rb") as stream:
        return file_digest(stream, algorithm).hexdigest()


def load_metadata(path, trials_path):
    if digest(path, "md5") != METADATA_MD5 or digest(trials_path, "md5") != TRIALS_MD5:
        raise ValueError("The metadata or official trial keys do not match the published checksums.")
    speakers = {}
    eligible = {}
    for line in path.read_text().splitlines()[1:]:
        original, identifier = line.split()
        visit_speaker, placement, _, utterance, _ = original.split("_")
        name = identifier + ".wav"
        speaker = visit_speaker[1:]
        speakers[name] = speaker
        match = PLACEMENT.fullmatch(placement)
        if match is not None and visit_speaker[0] in "FST":
            device, distance = match.groups()
            eligible[name] = Clip(speaker, visit_speaker[0], device, round(float(distance) * 100), placement, utterance)
    trials = {}
    for line in trials_path.read_text().splitlines():
        label, left, right = line.split()
        if label not in {"0", "1"} or (label == "1") != (speakers[left] == speakers[right]):
            raise ValueError("A source speaker identifier disagrees with the official trial key.")
        trials[frozenset((left, right))] = label == "1"
    return eligible, trials


def read_complete_wavs(archive, prefix):
    names = set()
    try:
        with tarfile.open(archive, "r|gz") as files:
            for member in files:
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if CLIP_NAME.fullmatch(name) is None or name in names:
                    raise ValueError(f"Unexpected or duplicate archive member {name}.")
                with files.extractfile(member) as content:
                    audio = content.read()
                if len(audio) != member.size:
                    raise ValueError(f"Incomplete audio member {name}.")
                names.add(name)
                yield name, audio
    except (EOFError, tarfile.ReadError) as exc:
        truncated = isinstance(exc, EOFError) or str(exc) == "unexpected end of data"
        if not prefix or not names or not truncated:
            raise


def normalized_wav(data):
    with wave.open(io.BytesIO(data), "rb") as source:
        channels, width, rate, frames, *_ = source.getparams()
    duration = frames * 1000 // rate
    if (channels, width, rate) == (1, 2, RATE):
        return data, duration
    pcm = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-ar", str(RATE), "-ac", "1", "-f", "s16le", "pipe:1",
    ], input=data, capture_output=True, check=True).stdout
    return pack_wave(pcm), duration


def select_clips(names, metadata):
    enrollment = defaultdict(list)
    probes = defaultdict(list)
    for name in sorted(set(names) & metadata.keys()):
        case = metadata[name]
        if case.visit == "F" and case.distance_cm <= 100:
            enrollment[case.speaker].append(name)
        elif case.visit in "ST" and (case.distance_cm <= 100 or case.distance_cm >= 300):
            probes[(case.speaker, case.visit, case.device, case.distance_cm)].append(name)
    far = {speaker for speaker, _, _, distance in probes if distance >= 300}
    eligible = sorted(enrollment.keys() & far)
    registered = {}
    for i, speaker in enumerate(eligible):
        if i % 3 == 2:
            continue
        by_utterance = {}
        for name in enrollment[speaker]:
            by_utterance.setdefault(metadata[name].utterance, name)
        registered[speaker] = list(by_utterance.values())[:MAX_CLIPS]
    picked = {names[0] for names in probes.values()}
    return registered, picked


def assess(archive, prefix, names):
    remaining = set(names)
    results, vectors, versions = {}, {}, set()
    for name, audio in read_complete_wavs(archive, prefix):
        if name not in remaining:
            continue
        wav, duration = normalized_wav(audio)
        row = {"source_sha256": sha256(audio).hexdigest(), "wav_sha256": sha256(wav).hexdigest(),
               "duration_ms": duration}
        if not MIN_SAMPLE_MS <= duration <= MAX_SAMPLE_SECONDS * 1000:
            row["quality"] = "outside_recorder_voiceprint_duration"
        else:
            result = extract_with_outcome(wav)
            versions.add(result.version)
            row["quality"] = result.rejection or "accepted"
            if result.embedding is not None:
                vectors[name] = result.embedding
                row.update(weight=result.weight, low_level=result.low_level)
        results[name] = row
        remaining.remove(name)
        if len(results) % 25 == 0:
            print(f"Evaluated {len(results)}/{len(names)} utterances", flush=True)
        if not remaining:
            break
    if remaining or len(versions) != 1:
        raise ValueError("The audio or inference configuration changed during evaluation.")
    return results, vectors, versions.pop()


def ordered_enrollments(candidates, results, vectors):
    # This is Recorder's normal-level-first order, then voiced duration × quality.
    qualified = (name for name in candidates if name in vectors)
    return sorted(qualified, key=lambda name: (results[name]["low_level"], -results[name]["weight"]))


def choose_enrollment(candidates, results, vectors):
    ordered = ordered_enrollments(candidates, results, vectors)
    return ordered[0] if ordered else candidates[0]


def compare(registered, probes, metadata, results, vectors, official_trials):
    usable = {speaker: vectors[name] for speaker, name in registered.items() if name in vectors}
    if len(usable) < 2:
        raise ValueError("Fewer than two early-visit enrollments passed Recorder's quality check.")
    groups, samples = defaultdict(list), {}
    for name in sorted(probes):
        case = metadata[name]
        row = {**vars(case), **results[name], "expected_known": case.speaker in registered}
        samples[name] = row
        if row["expected_known"] and case.speaker not in usable:
            row["comparison"] = "enrollment_rejected"
            continue
        score, gap, correct = None, None, False
        if name in vectors:
            scores = cosine_scores({"version": 1, "probe": vectors[name], "references": list(usable.values())})["scores"]
            ranked = sorted(zip(scores, usable, strict=True), key=lambda pair: (-pair[0], pair[1]))
            score, leader = ranked[0]
            gap, correct = score - ranked[1][0], leader == case.speaker
            row.update(comparison="scored", highest_contact=leader, score=score, gap=gap, correct_top_rank=correct)
            if case.speaker in registered:
                key = frozenset((name, registered[case.speaker]))
                row["listed_same_speaker_in_official_trials"] = official_trials.get(key)
        else:
            row["comparison"] = "probe_rejected"
        trial = Trial(row["expected_known"], correct, score, gap, case.distance_cm, device=case.device, session=name)
        groups[f"{case.visit}/{case.device}/{case.distance_cm}cm"].append(trial)
    return {
        "enrollment": {speaker: ({"wav": name, **vars(metadata[name]), **results[name]} if name is not None
                                 else {"wav": None, "speaker": speaker, "quality": "no_source"})
                       for speaker, name in registered.items()},
        "usable_enrollment_speakers": list(usable),
        "by_visit_device_distance": {key: score_summary(trials) for key, trials in sorted(groups.items())},
        "zero_unknown_candidate_conflicts": zero_unknown_candidate_conflicts(
            [trial for trials in groups.values() for trial in trials]),
        "probes": samples,
    }


def recorded_utterance(clip):
    return clip.speaker, clip.visit, clip.utterance


def holdout_names(archive_names, prefix_names, metadata):
    previous_utterances = {recorded_utterance(metadata[name]) for name in prefix_names if name in metadata}
    return {name for name in set(archive_names) - set(prefix_names) if name in metadata
            and recorded_utterance(metadata[name]) not in previous_utterances}


def read_verified_prefix(archive, prefix):
    if not 0 < prefix.stat().st_size < archive.stat().st_size:
        raise ValueError("The calibration prefix must be a shorter copy of the tested archive.")
    with archive.open("rb") as extended, prefix.open("rb") as original:
        for chunk in iter(lambda: original.read(1024 * 1024), b""):
            if extended.read(len(chunk)) != chunk:
                raise ValueError("The calibration prefix does not match the beginning of the tested archive.")
    return [name for name, _ in read_complete_wavs(prefix, True)]


def score_outcomes(comparison, threshold):
    def summarize(rows):
        trials = [Trial(row["expected_known"], row.get("correct_top_rank", False), row.get("score"),
                        row.get("gap"), row["distance_cm"]) for row in rows]
        totals = counts(trials, threshold)
        missing = sum(row["comparison"] == "enrollment_rejected" for row in rows)
        totals["known_enrollment_rejected"] = missing
        totals["known_quality_rejected"] -= missing
        return totals

    probes = list(comparison["probes"].values())
    return {"all": summarize(probes),
            "at_most_1m": summarize([row for row in probes if row["distance_cm"] <= 100]),
            "at_least_3m": summarize([row for row in probes if row["distance_cm"] >= 300])}


def frozen_holdout(calibration, validation, prefix, prefix_names):
    unknown = sorted({row["speaker"] for group in (calibration, validation) for row in group["probes"].values()
                      if not row["expected_known"]})
    holdout_unknown = set(unknown[1::2])
    calibration = {"probes": {name: row for name, row in calibration["probes"].items()
                              if row["expected_known"] or row["speaker"] not in holdout_unknown}}
    validation = {"probes": {name: row for name, row in validation["probes"].items()
                             if row["expected_known"] or row["speaker"] in holdout_unknown}}
    trials = [Trial(row["expected_known"], row["correct_top_rank"], row["score"], row["gap"], row["distance_cm"])
              for row in calibration["probes"].values() if row["comparison"] == "scored"]
    if not all(any(row.known == group for row in trials) for group in (True, False)):
        raise ValueError("The calibration prefix needs scored known and unknown trials.")
    threshold = train_threshold(trials)
    if threshold is None:
        raise ValueError("No candidate passed a diagnostic threshold fitted to the calibration prefix.")
    return {
        "calibration_prefix": {"bytes": prefix.stat().st_size, "sha256": digest(prefix, "sha256"),
                               "complete_wav_members": len(prefix_names)},
        "selection": "Keep the gallery from the calibration prefix. Use only recordings of untouched speaker/visit/utterance groups from the extension. Alternate sorted unenrolled speakers between calibration and holdout. Fit candidate cutoffs on the prefix only and keep them fixed for both visits and both distances.",
        "calibration_unknown_speakers": sorted({row["speaker"] for row in calibration["probes"].values()
                                                if not row["expected_known"]}),
        "holdout_unknown_speakers": sorted({row["speaker"] for row in validation["probes"].values()
                                           if not row["expected_known"]}),
        "candidate_cutoffs": threshold,
        "calibration": score_outcomes(calibration, threshold),
        "holdout": score_outcomes(validation, threshold),
        "holdout_rows": validation["probes"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("trial_keys", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--archive-prefix", action="store_true", help="Evaluate complete WAV members in a partial archive.")
    parser.add_argument("--holdout-prefix", type=Path, help="Freeze the gallery and tune candidate cutoffs using this shorter archive prefix.")
    args = parser.parse_args()
    size = args.archive.stat().st_size
    if args.archive_prefix and not 0 < size < ARCHIVE_BYTES:
        parser.error("The prefix must be shorter than the published archive.")
    if not args.archive_prefix and (size != ARCHIVE_BYTES or digest(args.archive, "md5") != ARCHIVE_MD5):
        parser.error("The full archive does not match the published checksum.")
    metadata, official_trials = load_metadata(args.metadata, args.trial_keys)
    archive_names = [name for name, _ in read_complete_wavs(args.archive, args.archive_prefix)]
    prefix_names = read_verified_prefix(args.archive, args.holdout_prefix) if args.holdout_prefix else archive_names
    registered, probes = select_clips(prefix_names, metadata)
    extra = set()
    if args.holdout_prefix:
        _, extra = select_clips(holdout_names(archive_names, prefix_names, metadata), metadata)
        if not extra:
            raise ValueError("The archive extension contains no independent late-visit probes.")
    print(f"Complete archive members {len(archive_names)}, planned registrations {len(registered)}, probes {len(probes)}, holdout {len(extra)}", flush=True)
    candidates = {name for choices in registered.values() for name in choices}
    results, vectors, version = assess(args.archive, args.archive_prefix, candidates | probes | extra)
    for field in ("source_sha256", "wav_sha256"):
        if {results[name][field] for name in candidates | probes} & {results[name][field] for name in extra}:
            raise ValueError("The holdout repeats calibration audio.")
    first = {speaker: choices[0] for speaker, choices in registered.items()}
    selected = {speaker: choose_enrollment(choices, results, vectors) for speaker, choices in registered.items()}
    comparison = compare(selected, probes, metadata, results, vectors, official_trials)
    report = {
        "mode": "diagnostic",
        "source": {"dataset": DATASET, "record": ARCHIVE_RECORD, "archive_is_prefix": args.archive_prefix,
                   "archive_bytes_read": size, "archive_sha256": digest(args.archive, "sha256"),
                   "published_full_archive_md5": ARCHIVE_MD5, "metadata_md5": METADATA_MD5, "trials_md5": TRIALS_MD5},
        "protocol": {"selection": "At most four distinct visit-F utterances per speaker at <=1 m in archive ID order, and earliest archive ID per speaker, device, distance and later visit. Sorted speakers with a near reference and a far probe supply the gallery, with every third held out. The same probe set compares the first reference with automatic selection using Recorder's quality order.",
                     "visits": "F, S, T are collection visits. The official corpus describes visits 7–15 days apart. Per-utterance calendar dates are unavailable.",
                     "quality": "Whole public speech excerpts with Recorder PCM normalization and its minimum and maximum sample duration. No product enrollment or calibration profile is generated."},
        "inference": dict(zip(("model", "model_revision", "quality_version"), version, strict=True)),
        "complete_wav_members": len(archive_names),
        "selected_utterances": len(results),
        "distinct_probe_recorded_utterances": len({(metadata[name].speaker, metadata[name].visit, metadata[name].utterance)
                                                    for name in probes}),
        "enrollment_candidates": {speaker: [{"wav": name, **vars(metadata[name]), **results[name]} for name in choices]
                                  for speaker, choices in registered.items()},
        "first_sample_control": compare(first, probes, metadata, results, vectors, official_trials),
        **comparison,
    }
    if args.holdout_prefix:
        validation = compare(selected, extra, metadata, results, vectors, official_trials)
        report["frozen_holdout"] = frozen_holdout(comparison, validation, args.holdout_prefix, prefix_names)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
