"""Measure the deployed voiceprint pipeline on simultaneous distant microphones."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path
from statistics import median
import subprocess
import tarfile
import wave

from calibrate_voiceprints import Trial, extract_with_outcome, pack_wave, score_summary, zero_unknown_candidate_conflicts
from voice_match import cosine_scores
from voiceprint import MAX_SAMPLE_SECONDS, SAMPLE_RATE


DATASET = "https://3dspeaker.github.io/"
ARCHIVE_MD5 = "45972606dd10d3f7c1c31f27acdfbed7"
SETUPS = {
    "pc-to-recorder-and-array": (("PC", "0.2M"), ("RP", "3M"), ("ARRAY-CH1", "4M")),
    "iphone-to-ipad": (("IPHONE", "1M"), ("IPAD", "3M")),
}


@dataclass(frozen=True)
class Clip:
    name: str
    speaker: str
    utterance: str
    device: str
    distance_cm: int


def digest(path, algorithm):
    with path.open("rb") as data:
        return file_digest(data, algorithm).hexdigest()


def read_setups(metadata, utterance_count=3, microphone_setups=None, *, keep_all_utterances=False,
                dialects=("Standard Mandarin",)):
    segments = defaultdict(lambda: defaultdict(dict))
    with tarfile.open(metadata) as archive, archive.extractfile("files/test_utt2info.csv") as table:
        for row in csv.DictReader(io.TextIOWrapper(table, encoding="utf-8", newline="")):
            if (dialects is not None and row["Dialect"] not in dialects) or not row["Distance"]:
                continue
            speaker, utterance = row["Spk-id"], row["Seg-id"]
            position = (row["Device"], row["Distance"])
            captures = segments[speaker][utterance]
            if position in captures:
                raise ValueError(f"Duplicate microphone placement for {utterance}: {position}")
            captures[position] = Clip(row["Utt-id"], speaker, utterance, position[0],
                                      round(float(position[1].removesuffix("M")) * 100))

    setups = {}
    for setup, positions in (SETUPS if microphone_setups is None else microphone_setups).items():
        people = {}
        for speaker, utterances in sorted(segments.items()):
            complete = [tuple(captures[position] for position in positions)
                        for _, captures in sorted(utterances.items()) if all(position in captures for position in positions)]
            if len(complete) >= utterance_count:
                people[speaker] = complete if keep_all_utterances else complete[:utterance_count]
        setups[setup] = people
    return setups


def assess_audio(archive, clips, *, include_weights=False):
    remaining = {f"test/{clip.speaker}/{clip.name}.wav": clip for clip in clips}
    results, vectors, versions = {}, {}, set()
    with tarfile.open(archive, "r|gz") as recordings:
        for member in recordings:
            clip = remaining.pop(member.name, None)
            if clip is None:
                continue
            with recordings.extractfile(member) as audio:
                original = audio.read()
            with wave.open(io.BytesIO(original), "rb") as wav:
                channels, width, rate, frames, *_ = wav.getparams()
            duration_ms = round(frames * 1000 / rate)
            normalized = original
            if (channels, width, rate) != (1, 2, SAMPLE_RATE):
                pcm = subprocess.run([
                    "ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-ar", str(SAMPLE_RATE),
                    "-ac", "1", "-f", "s16le", "pipe:1",
                ], input=original, capture_output=True, check=True).stdout
                normalized = pack_wave(pcm)
            row = dict(source_sha256=sha256(original).hexdigest(), wav_sha256=sha256(normalized).hexdigest(),
                       duration_ms=duration_ms, device=clip.device, distance_cm=clip.distance_cm,
                       speaker=clip.speaker, utterance=clip.utterance)
            if frames > MAX_SAMPLE_SECONDS * rate:
                row["result"] = "over_inference_duration_limit"
            else:
                assessment = extract_with_outcome(normalized)
                versions.add(assessment.version)
                row["result"] = assessment.rejection or "accepted"
                row["accepted_with_quiet_confirmation"] = assessment.low_level
                if assessment.embedding is not None:
                    if include_weights:
                        row["selection_weight"] = assessment.weight
                    vectors[clip.name] = assessment.embedding
            results[clip.name] = row
            if len(results) % 25 == 0:
                print(f"Assessed {len(results)} of {len(clips)} recordings", flush=True)
            if not remaining:
                break
    if remaining or len(versions) != 1:
        raise ValueError(f"Expected one inference version and all clips, got {versions!r} and {len(remaining)} missing.")
    return results, vectors, versions.pop()


def evaluate_setup(people, results, vectors):
    # Partition by the public anonymous speaker IDs before checking audio or scores.
    enrolled = dict(list(people.items())[::2])
    enrollment = {speaker: utterances[0][0].name for speaker, utterances in enrolled.items()}
    gallery = {speaker: vectors[name] for speaker, name in enrollment.items() if name in vectors}
    if len(gallery) < 2:
        raise ValueError("At least two registered speakers must clear the current quality checks.")
    trials = defaultdict(list)
    probe_quality = defaultdict(Counter)
    deltas = defaultdict(list)
    pairs_at_both_distances = Counter()
    distant_positions = set()
    details = {}
    for speaker, utterances in people.items():
        enrollment_available = speaker not in enrolled or speaker in gallery
        for utterance in utterances[1:]:
            near_score = None
            for index, clip in enumerate(utterance):
                vector = vectors.get(clip.name)
                score, gap, leader = None, None, None
                if vector is not None and enrollment_available:
                    scores = cosine_scores({"version": 1, "probe": vector, "references": list(gallery.values())})["scores"]
                    ranked = sorted(zip(scores, gallery, strict=True), key=lambda row: (-row[0], row[1]))
                    score, leader = ranked[0]
                    gap = score - ranked[1][0]
                details[clip.name] = {"expected_known": speaker in enrolled, "enrollment_available": enrollment_available,
                                      "leader": leader, "score": score, "gap": gap}
                position = f"{clip.device}/{clip.distance_cm}cm"
                probe_quality[position][results[clip.name]["result"]] += 1
                probe_quality[position]["accepted_with_quiet_confirmation"] += results[clip.name].get(
                    "accepted_with_quiet_confirmation", False)
                if enrollment_available:
                    trials[position].append(Trial(speaker in enrolled, speaker == leader, score, gap,
                                                  clip.distance_cm, device=clip.device, session=clip.name))
                if index == 0:
                    near_score = score
                    continue
                distant_positions.add(position)
                if near_score is not None and score is not None:
                    role = "known" if speaker in enrolled else "unknown"
                    pairs_at_both_distances[(position, role)] += 1
                    deltas[(position, role)].append(score - near_score)
    by_position = {}
    for position, rows in trials.items():
        by_position[position] = {
            "scores": score_summary(rows),
            "zero_unknown_candidate_conflicts": zero_unknown_candidate_conflicts(rows),
        }
        if position in distant_positions:
            by_position[position]["paired_comparisons_with_near"] = {
                role: pairs_at_both_distances[(position, role)] for role in ("known", "unknown")
            }
            by_position[position]["median_best_score_change_from_near"] = {
                role: round(median(values), 6) for role in ("known", "unknown") if (values := deltas[(position, role)])
            }
    return {"speaker_count": len(people), "planned_enrollments": enrollment, "usable_enrollments": list(gallery),
            "probe_quality_by_device_distance": dict(probe_quality),
            "zero_unknown_candidate_conflicts_across_positions": zero_unknown_candidate_conflicts(
                [trial for rows in trials.values() for trial in rows]),
            "by_device_distance": by_position, "probe_scores": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    if digest(args.archive, "md5") != ARCHIVE_MD5:
        parser.error("The test archive does not match the published MD5.")
    setups = read_setups(args.metadata)
    clips = set()
    for people in setups.values():
        for i, utterances in enumerate(people.values()):
            if i % 2 == 0:
                clips.add(utterances[0][0])
            for probes in utterances[1:]:
                clips.update(probes)
    results, vectors, version = assess_audio(args.archive, clips)
    report = {
        "mode": "diagnostic",
        "source": {"dataset": DATASET, "test_archive_md5": ARCHIVE_MD5,
                   "metadata_archive_sha256": digest(args.metadata, "sha256")},
        "protocol": {"population": "All published test speakers with at least three Standard Mandarin utterances at every listed placement.",
                     "selection": "Alternate sorted speaker IDs form the gallery and the unknown group. The first eligible utterance supplies the near reference, and two different utterances supply paired probes. Clips carry original levels.",
                     "pairing": "Near and distant microphones recorded the same probe utterance simultaneously. Recording dates are unavailable. Device effects accompany distance changes.",
                     "scoring": "Missing enrollment excludes that known speaker from scoring but leaves all probe recordings in quality counts.",
                     "placements": SETUPS},
        "inference": dict(zip(("model", "model_revision", "quality_version"), version, strict=True)),
        "setups": {name: evaluate_setup(people, results, vectors) for name, people in setups.items()},
        "recordings": results,
    }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
