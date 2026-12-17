"""Measure Recorder voiceprint acceptance on paired RealMAN static speech recordings."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from calibrate_voiceprints import (
    MIN_SAMPLE_MS,
    RATE,
    Case,
    extract_with_outcome,
    pack_wave,
    score_summary,
    score_trials,
)
from voiceprint import ACTIVE_FRAME_RMS_FLOOR, FRAME_SAMPLES, MAX_SAMPLE_SECONDS, MIN_VOICED_MS


REVISION = "fea47505cae8041f4b652b0954ba61c77d2b6df1"
SOURCE = f"https://huggingface.co/datasets/AISHELL/RealMAN/resolve/{REVISION}"
METADATA = "test_static_source_location.csv"
INPUT_DIGESTS = {
    METADATA: "e9d105b32ec7d4bb8d4ff86623e1894e79f42c176fdbf45daa5df33ee4b59a1d",
    "OfficeLobby.rar": "a554dd62d6260d58dd126257179306d5612e9dc880a882d5af82ec22db39835c",
    "OfficeRoom3.rar": "746712ba35dfcd9a8aae478b252f9673034d0641ccdf358995cb10ac0de45d78",
    "LivingRoom2.rar": "17641c2711d28589b3c6614bcae4073c87af307bf2d1fc72a9d791916d138f7d",
    "OfficeLobby-noisy.rar": "0f9f527962621c858b1bbf1be49d612e7263f42979663a94c415d6ea8af17181",
    "OfficeRoom3-noisy.rar": "35325b09878c74cf66f82d6d6b64109578eb76e814fe9342a32169e865cc3b57",
}
SOURCE_RATE = 48_000
MAX_SEGMENT_MS = MAX_SAMPLE_SECONDS * 1000
REFERENCES = 3
PROBES = 7
GAINS_DB = (0, 12, 24)
STATIC_FILE = re.compile(
    r"test/ma_noisy_speech/([a-zA-Z0-9-]+)/static/([a-zA-Z0-9]+)/(TEST_S_[a-zA-Z0-9_]+)\.flac"
)
KNOWN = {"0023", "0010"}


@dataclass(frozen=True)
class Recording:
    room: str
    speaker: str
    filename: str
    distance_cm: int
    recording_offset: int

    def archive_path(self):
        return f"{self.room}/static/{self.speaker}/{self.filename}_CH0.flac"

    def case(self):
        return Case(self.speaker, self.filename, 0, self.distance_cm, "validation",
                    device="RealMAN array, channel 0", environment=self.room)


def select_recordings(metadata):
    by_room = defaultdict(list)
    seen = set()
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            match = STATIC_FILE.fullmatch(row["filename"])
            if not match:
                raise ValueError("Unexpected RealMAN static recording filename.")
            room, speaker, name = match.groups()
            if name in seen:
                raise ValueError("Duplicate RealMAN static recording.")
            seen.add(name)
            start, end = int(row["real_st"]), int(row["real_ed"])
            duration_ms = (end - start) * 1000 // SOURCE_RATE
            if not MIN_SAMPLE_MS <= duration_ms <= MAX_SEGMENT_MS:
                continue
            distance = median(float(value) for value in row["distance"].split(","))
            # Negative distances indicate missing annotations on some source files.
            if distance > 0:
                by_room[room].append(Recording(room, speaker, name, round(distance * 100), start))

    def candidates(room, speaker, minimum, maximum):
        return sorted((row for row in by_room[room] if row.speaker == speaker
                       and minimum <= row.distance_cm <= maximum), key=lambda row: (row.recording_offset, row.filename))

    nearby = candidates("OfficeLobby", "0023", 120, 160)
    refs = nearby[:REFERENCES] + candidates("LivingRoom2", "0010", 150, 210)[:REFERENCES]
    groups = {
        "office_lobby_near": nearby[REFERENCES:REFERENCES + PROBES],
        "office_lobby_far": candidates("OfficeLobby", "0023", 225, 280)[:PROBES],
        "office_room3_unknown": candidates("OfficeRoom3", "P0006", 250, 350)[:PROBES],
    }
    if len(refs) != 2 * REFERENCES or any(len(rows) != PROBES for rows in groups.values()):
        raise ValueError("The archive does not contain the fixed reference and probe groups.")
    return refs, groups


def verify_input(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != INPUT_DIGESTS[path.name]:
        raise ValueError(f"Input differs from the pinned RealMAN revision: {path.name}.")
    return digest


def prepare_pcm(path):
    pcm = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ar", str(RATE), "-ac", "1",
        "-c:a", "pcm_s16le", "-f", "s16le", "-",
    ], capture_output=True, check=True).stdout
    duration = len(pcm) * 1000 // (RATE * 2)
    if not MIN_SAMPLE_MS <= duration <= MAX_SEGMENT_MS:
        raise ValueError(f"Unexpected WAV duration for {path.name}: {duration} ms.")
    return np.frombuffer(pcm, dtype="<i2"), duration


def level_stats(samples):
    values = samples.astype(np.float32)
    frames = values[:values.size // FRAME_SAMPLES * FRAME_SAMPLES].reshape(-1, FRAME_SAMPLES)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return {
        "peak_pcm16": int(np.abs(values).max()),
        "median_frame_rms": round(float(np.median(rms)), 3),
        "active_ms": int(np.count_nonzero(rms >= ACTIVE_FRAME_RMS_FLOOR)) * FRAME_SAMPLES * 1000 // RATE,
    }


def measure_gain(samples, duration, gain_db, version):
    result = {"duration_ms": duration, "pcm_sha256": None, "rejection": None,
              "voiced_quality_weight": None, "embedding": None}
    if gain_db == 0:
        boosted = samples
    else:
        scaled = np.rint(samples.astype(np.float64) * 10 ** (gain_db / 20))
        if np.abs(scaled).max() >= 32760:
            return {**result, "rejection": "diagnostic_gain_would_clip"}, version
        boosted = scaled.astype("<i2")
    pcm = boosted.tobytes()
    assessment = extract_with_outcome(pack_wave(pcm))
    if version is not None and version != assessment.version:
        raise ValueError("Inference model or its quality rules changed.")
    version = assessment.version
    result["voiced_quality_weight"] = assessment.weight
    result["embedding"] = assessment.embedding
    return {**result, "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
            "rejection": assessment.rejection, "levels": level_stats(boosted)}, version


def prepare_recordings(root, recordings, condition):
    rooms = defaultdict(list)
    for recording in recordings:
        rooms[recording.room].append(recording)
    prepared = {}
    archives = {}
    for room, files in rooms.items():
        suffix = "-noisy" if condition == "mixed_noise" else ""
        archive = root / f"{room}{suffix}.rar"
        source_path = f"test/ma_noisy_speech/{room}.rar" if suffix else f"test_raw/ma_speech/{room}.rar"
        archives[room] = {"sha256": verify_input(archive), "source": f"{SOURCE}/{source_path}"}
        with TemporaryDirectory(prefix="recorder-realman-") as folder:
            subprocess.run(["bsdtar", "-xf", str(archive), "-C", folder, "--",
                            *(recording.archive_path() for recording in files)], check=True)
            for recording in files:
                prepared[recording.filename] = prepare_pcm(Path(folder) / recording.archive_path())
    return prepared, archives


def extract_recordings(root, recordings, condition, version):
    prepared, archives = prepare_recordings(root, recordings, condition)
    results = {gain: {} for gain in GAINS_DB}
    for recording in recordings:
        samples, duration = prepared[recording.filename]
        for gain in GAINS_DB:
            measurement, version = measure_gain(samples, duration, gain, version)
            results[gain][recording.filename] = {"archive_entry": recording.archive_path(), **measurement}
    return results, archives, version


def group_result(group, raw, mixed, gallery):
    comparisons = [{"recording": record.filename, "speaker": record.speaker, "distance_cm": record.distance_cm,
                    "raw": public_result(raw[record.filename]), "mixed_noise": public_result(mixed[record.filename])}
                   for record in group]
    if any(row["raw"]["duration_ms"] != row["mixed_noise"]["duration_ms"] for row in comparisons):
        raise ValueError("At least one raw and mixed pair has different duration.")
    labels = {case.speaker for case, _ in gallery}
    per_condition = {}
    by_condition = {"raw": raw, "mixed_noise": mixed}
    trials = {}
    for condition, observations in by_condition.items():
        records = [observations[record.filename] for record in group]
        counters = Counter(item["rejection"] or "embedding_available" for item in records)
        per_condition[condition] = {"quality": dict(counters)}
        if labels == KNOWN:
            trials[condition] = score_trials([(record.case(), value["embedding"])
                                             for record, value in zip(group, records, strict=True)], gallery)
            per_condition[condition]["ranked"] = score_summary(trials[condition])
    lost = sum(row["raw"]["rejection"] is None and row["mixed_noise"]["rejection"] is not None for row in comparisons)
    gained = sum(row["raw"]["rejection"] is not None and row["mixed_noise"]["rejection"] is None for row in comparisons)
    shifts = [b.score - a.score for a, b in zip(trials.get("raw", ()), trials.get("mixed_noise", ()), strict=True)
              if a.score is not None and b.score is not None]
    return {
        "distance_cm": {"min": min(row.distance_cm for row in group), "max": max(row.distance_cm for row in group)},
        "conditions": per_condition, "paired_quality_losses": lost, "paired_quality_gains": gained,
        "scored_at_both_noise_conditions": len(shifts),
        "median_top_score_change_with_noise": round(median(shifts), 6) if shifts else None,
        "probes": comparisons,
    }


def public_result(result):
    return {key: value for key, value in result.items() if key != "embedding"}


def report_gain(refs, tests, raw, mixed):
    gallery = [(record.case(), raw[record.filename]["embedding"]) for record in refs if raw[record.filename]["embedding"] is not None]
    return {
        "reference_speakers_scored": sorted({case.speaker for case, _ in gallery}),
        "references": [{"speaker": ref.speaker, "distance_cm": ref.distance_cm, **public_result(raw[ref.filename])}
                       for ref in refs],
        "probe_groups": {name: group_result(group, raw, mixed, gallery) for name, group in tests.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Directory containing the pinned RealMAN CSV and room archives")
    args = parser.parse_args()
    metadata = args.input / METADATA
    metadata_digest = verify_input(metadata)
    refs, tests = select_recordings(metadata)
    probes = [row for group in tests.values() for row in group]
    raw, raw_sources, version = extract_recordings(args.input, refs + probes, "raw", None)
    mixed, mixed_sources, version = extract_recordings(args.input, probes, "mixed_noise", version)
    print(json.dumps({
        "status": "diagnostic", "dataset": "AISHELL/RealMAN", "license": "CC-BY-4.0",
        "revision": REVISION, "source_method": "Loudspeaker replay captured in real rooms, with published distance annotations.",
        "sample_selection": "First eligible static recordings by source offset within each speaker, room and distance band.",
        "metadata": {"source": f"{SOURCE}/test/{METADATA}", "sha256": metadata_digest},
        "archives": {"raw": raw_sources, "mixed_noise": mixed_sources},
        "model": dict(zip(("id", "revision", "quality_version"), version, strict=True)) if version else None,
        "quality_floor": {"active_frame_rms_pcm16": ACTIVE_FRAME_RMS_FLOOR, "minimum_active_ms": MIN_VOICED_MS},
        "measurements_by_gain_db": {gain: report_gain(refs, tests, raw[gain], mixed[gain]) for gain in GAINS_DB},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
