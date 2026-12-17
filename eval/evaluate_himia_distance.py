"""Run a distance diagnostic on the published HI-MIA development recordings."""

import argparse
import hashlib
import io
import json
import re
import tarfile
import wave
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from calibrate_voiceprints import (
    MIN_SAMPLE_MS,
    RATE,
    Case,
    by_distance,
    diagnostic_score_ranges,
    extract,
    pack_wave,
    score_summary,
    score_trials,
)
from voiceprint import MAX_SAMPLE_SECONDS, SampleRejected, pcm_quality


DISTANCES = {"2": 100, "5": 300, "6": 500}  # HI-MIA paper, figure 1
CHANNEL_ZERO = re.compile(r"(SV[0-9]+)_(2|5|6)_00_([NSF][0-9]+)\.wav")
DEV_ARCHIVE_URL = "https://www.openslr.org/resources/85/dev.tar.gz"
MAPPING_URL = "https://www.openslr.org/resources/85/filename_mapping.tar.gz"
SPEAKERS = 8
UTTERANCES_PER_PROBE = 5


def wav_pcm(data):
    with wave.open(io.BytesIO(data), "rb") as recording:
        if (recording.getnchannels(), recording.getsampwidth(), recording.getframerate()) != (1, 2, RATE):
            raise ValueError("HI-MIA array WAV must be mono 16 kHz PCM16.")
        pcm = recording.readframes(recording.getnframes())
        if len(pcm) != recording.getnframes() * 2:
            raise ValueError("HI-MIA array WAV is incomplete.")
        return pcm


def read_array_recordings(archive, mapping):
    names, expected = {}, defaultdict(set)
    with tarfile.open(mapping) as files:
        for line in files.extractfile("dev_filename_mapping.txt"):
            original, canonical = line.decode("ascii").split()
            match = CHANNEL_ZERO.fullmatch(canonical)
            if match:
                speaker, point, utterance = match.groups()
                key = (utterance, DISTANCES[point])
                if original in names or key in expected[speaker]:
                    raise ValueError("Duplicate HI-MIA microphone mapping.")
                names[original] = (speaker, key)
                expected[speaker].add(key)

    recordings = {}
    with tarfile.open(archive, "r|gz") as files:
        for member in files:
            original = member.name.rsplit("/", 1)[-1]
            if not member.isfile() or original not in names:
                continue
            speaker, key = names[original]
            if speaker not in recordings:
                if len(recordings) == SPEAKERS:
                    continue
                recordings[speaker] = {}
            pcm = wav_pcm(files.extractfile(member).read())
            if key in recordings[speaker]:
                raise ValueError(f"Duplicate HI-MIA recording for {speaker}, {key}.")
            recordings[speaker][key] = (original, pcm)
            if len(recordings) == SPEAKERS and all(expected[speaker] == set(rows) for speaker, rows in recordings.items()):
                return recordings
    raise ValueError("Archive must include the first eight complete development speaker folders.")


def original_quality(recordings, embed):
    counts = defaultdict(Counter)
    longest = Counter()
    for rows in recordings.values():
        for (_, distance), (_, pcm) in rows.items():
            duration_ms = len(pcm) * 1000 // (2 * RATE)
            longest[distance] = max(longest[distance], duration_ms)
            counts[distance]["recordings"] += 1
            if duration_ms < MIN_SAMPLE_MS:
                counts[distance]["shorter_than_recorder_minimum"] += 1
                continue
            counts[distance]["sent_to_inference"] += 1
            result = embed(pack_wave(pcm))
            if result is None:
                try:
                    pcm_quality(np.frombuffer(pcm, dtype="<i2"))
                except SampleRejected as error:
                    counts[distance][error.code] += 1
                else:
                    counts[distance]["rejected_after_pcm_check"] += 1
            else:
                counts[distance]["scored"] += 1
    return {distance: dict(counts[distance], longest_ms=longest[distance]) for distance in DISTANCES.values()}


def paired_distance_effect(cases, trials):
    groups = defaultdict(dict)
    for (case, _), trial in zip(cases, trials, strict=True):
        groups[case.session][case.distance_cm] = trial
    result = {}
    for distance in (300, 500):
        pairs = [(group[100], group[distance]) for group in groups.values()]
        comparisons = {}
        for role, known in (("known", True), ("unknown", False)):
            matching = [(near, far) for near, far in pairs if near.known == known]
            scored = [(near, far) for near, far in matching if near.score is not None and far.score is not None]
            deltas = [far.score - near.score for near, far in scored]
            comparisons[role] = {
                "paired_probes": len(matching),
                "scored_at_both_distances": len(scored),
                "median_top_score_change_from_100_cm": round(median(deltas), 6) if deltas else None,
            }
            if known:
                comparisons[role]["correct_at_100_cm_only"] = sum(near.leader_is_correct and not far.leader_is_correct for near, far in scored)
                comparisons[role]["correct_at_far_distance_only"] = sum(far.leader_is_correct and not near.leader_is_correct for near, far in scored)
        result[distance] = comparisons
    return result


def paired_repetitions(recordings, embed):
    gallery = []
    probes = defaultdict(list)
    provenance = []
    groups = {
        "enrollment": (0, 1),
        "calibration": (2, 3),
        "validation": (4, 5),
    }
    for index, (speaker, rows) in enumerate(recordings.items()):
        speaker_label = f"person-{index + 1:02d}"
        known = index < 4
        roles = groups if known else {"calibration" if index < 6 else "validation": (0, 1)}
        distances = set(DISTANCES.values())
        named = defaultdict(set)
        for utterance, distance in rows:
            if utterance.startswith("N"):
                named[utterance].add(distance)
        matched = sorted(utterance for utterance, present in named.items() if present == distances)
        for role, blocks in roles.items():
            for block in blocks:
                start = block * UTTERANCES_PER_PROBE
                utterances = matched[start:start + UTTERANCES_PER_PROBE]
                if len(utterances) != UTTERANCES_PER_PROBE:
                    raise ValueError(f"Not enough paired normal-speed utterances for {speaker}.")
                group = f"{speaker_label}-{role}-{block}"
                for distance in sorted({100} if role == "enrollment" else distances):
                    records = [rows[utterance, distance] for utterance in utterances]
                    pcm = b"".join(audio for _, audio in records)
                    sample_ms = len(pcm) * 1000 // (2 * RATE)
                    if not MIN_SAMPLE_MS <= sample_ms <= MAX_SAMPLE_SECONDS * 1000:
                        raise ValueError(f"Unexpected duration for {group} at {distance} cm.")
                    result = embed(pack_wave(pcm))
                    # The diagnostic has no recorded calendar dates. Day summaries are omitted.
                    case = Case(speaker_label, group, 0, distance, role, device="HI-MIA microphone array, channel 0")
                    if role == "enrollment" and result is not None:
                        gallery.append((case, result[2]))
                    elif role != "enrollment":
                        probes[role].append((case, None if result is None else result[2]))
                    provenance.append({
                        "group": group, "person": speaker_label, "split": role, "distance_cm": distance,
                        "original_wavs": [name for name, _ in records],
                        "canonical_utterances": utterances,
                        "assembled_pcm_sha256": hashlib.sha256(pcm).hexdigest(),
                        "sample_ms": sample_ms, "scored": result is not None,
                    })
    enrolled = {case.speaker for case, _ in gallery}
    intended = {f"person-{index:02d}" for index in range(1, 5)}
    missing_references = intended - enrolled
    scores = {}
    for split, cases in probes.items():
        eligible = [(case, vector) for case, vector in cases if case.speaker not in missing_references]
        trials = score_trials(eligible, gallery) if len(enrolled) >= 2 else []
        scores[split] = {
            "known_probes_without_enrolled_reference": dict(Counter(
                case.distance_cm for case, _ in cases if case.speaker in missing_references
            )),
            "by_distance_cm": {
                distance: {
                    **score_summary(rows),
                    "top_score_ranges": diagnostic_score_ranges(rows),
                } for distance, rows in sorted(by_distance(trials).items())
            },
            "paired_change_from_100_cm": paired_distance_effect(eligible, trials) if trials else {},
        }
    return scores, provenance, sorted(enrolled), sorted(missing_references)


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="HI-MIA dev.tar.gz or its opening 1 GiB")
    parser.add_argument("mapping", type=Path, help="HI-MIA filename_mapping.tar.gz")
    args = parser.parse_args()
    recordings = read_array_recordings(args.archive, args.mapping)
    version = None

    def embed(wav):
        nonlocal version
        result = extract(wav)
        if result is not None:
            if version is None:
                version = result[0]
            if version != result[0]:
                raise ValueError("Inference model or quality rules changed during the diagnostic.")
        return result

    original = original_quality(recordings, embed)
    scores, provenance, enrolled, missing_references = paired_repetitions(recordings, embed)
    print(json.dumps({
        "status": "diagnostic", "dataset": "OpenSLR HI-MIA SLR85 development subset",
        "license": "Apache-2.0",
        "sources": {"dataset": "https://www.openslr.org/85/", "paper": "https://arxiv.org/abs/1912.01231",
                    "archive": DEV_ARCHIVE_URL, "mapping": MAPPING_URL},
        "archive_input_bytes": args.archive.stat().st_size, "archive_input_sha256": file_digest(args.archive),
        "mapping_sha256": file_digest(args.mapping),
        "speaker_selection": "first eight speakers in archive traversal order with complete channel-zero data",
        "measured_distances_cm": list(DISTANCES.values()), "minimum_sample_ms": MIN_SAMPLE_MS,
        "model": dict(zip(("id", "revision", "quality_version"), version, strict=True)) if version else None,
        "original_utterances": original,
        "paired_repetitions": {
            "construction": "Five different normal-speed utterances concatenated without added samples or gain changes.",
            "enrollment": "Two 100 cm samples per intended reference speaker, using separate utterances from all probes.",
            "enrolled_speakers": enrolled,
            "speakers_rejected_on_both_enrollment_samples": missing_references,
            "unknown_speakers": {"calibration": 2, "validation": 2},
            "calendar_dates": "unverified",
            "splits": scores,
            "sources": provenance,
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
