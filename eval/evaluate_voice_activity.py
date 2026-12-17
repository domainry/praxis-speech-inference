"""Compare voiceprint activity gates using existing local model snapshots."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from calibrate_voiceprints import MIN_SAMPLE_MS, RATE
from evaluate_realman_voiceprints import METADATA, prepare_recordings, select_recordings, verify_input
from evaluate_voice_overlap import load_audio, read_manifest, reference_class
from models import MODELS, ModelSnapshotMissing, model_path
from speaker_overlap import (
    MIN_SPEAKER_TURN_FRAMES,
    MODEL_SHA256,
    configured_overlap_detector,
    speech_ranges,
    voice_context,
)
from voiceprint import (
    MAX_CLIPPED_FRACTION, MIN_ACTIVE_FRACTION, MIN_VOICED_MS, SampleRejected, pcm_quality,
)


PROBE_MS = 3000
GATES = ("pcm", "fsmn", "pyannote", "intersection")


@dataclass(frozen=True)
class Probe:
    id: str
    dataset: str
    reference: str
    pcm: np.ndarray
    start: int
    end: int
    source: dict


def load_fsmn():
    from funasr import AutoModel

    snapshot = model_path("vad_model")
    marker = snapshot / ".recorder-model.json"
    if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")) != list(MODELS["vad_model"]):
        raise ModelSnapshotMissing("vad_model")
    return AutoModel(model=str(snapshot), device="cpu", ncpu=1, trust_remote_code=False, disable_update=True,
                     disable_pbar=True, disable_log=True, log_level="ERROR")


def fsmn_mask(model, probe):
    left, right = voice_context(probe.pcm.size, probe.start, probe.end)
    signal = probe.pcm[left:right].astype(np.float32) / 32768.0
    rows = model.generate(input=signal, fs=RATE, cache={}, is_final=True)
    if len(rows) != 1 or not isinstance(rows[0].get("value"), list):
        raise ValueError("Unexpected FSMN VAD result.")
    mask = np.zeros(probe.end - probe.start, dtype=np.bool_)
    for pair in rows[0]["value"]:
        if len(pair) != 2 or any(type(value) is not int for value in pair) or not 0 <= pair[0] < pair[1]:
            raise ValueError("Invalid FSMN VAD interval.")
        start = left + pair[0] * RATE // 1000
        end = min(right, left + pair[1] * RATE // 1000)
        begin = max(start, probe.start)
        finish = min(end, probe.end)
        if begin < finish:
            mask[begin - probe.start:finish - probe.start] = True
    return mask


def pyannote_mask(windows, start, end):
    mask = np.zeros(end - start, dtype=np.bool_)
    for starts, ends in speech_ranges(windows, start, end):
        for first, last in zip(starts, ends, strict=True):
            mask[first - start:last - start] = True
    return mask


def gate_result(available, quality_rejection, overlap, turns):
    if quality_rejection:
        return quality_rejection
    if not available:
        return "voice_sample_quiet"
    if overlap:
        return "voice_sample_overlap"
    if turns >= MIN_SPEAKER_TURN_FRAMES:
        return "voice_sample_speaker_turn"
    return "accepted"


def evaluate_probe(probe, vad, overlap_detector):
    samples = probe.pcm[probe.start:probe.end]
    windows, overlap, turns = overlap_detector.inspect_probe(probe.pcm, probe.start, probe.end)
    fsmn = fsmn_mask(vad, probe)
    pyannote = pyannote_mask(windows, probe.start, probe.end)
    clipped = np.count_nonzero(np.abs(samples.astype(np.int32)) >= 32760) / samples.size > MAX_CLIPPED_FRACTION
    outcomes = {}
    try:
        voiced, _ = pcm_quality(samples)
        outcomes["pcm"] = {"voiced_ms": voiced, "outcome": gate_result(True, None, overlap, turns)}
    except SampleRejected as error:
        outcomes["pcm"] = {"voiced_ms": None, "outcome": error.code}
    for name, mask in zip(GATES[1:], (fsmn, pyannote, fsmn & pyannote), strict=True):
        active = int(np.count_nonzero(mask))
        voiced_ms = active * 1000 // RATE
        available = voiced_ms >= MIN_VOICED_MS and active >= MIN_ACTIVE_FRACTION * mask.size
        outcomes[name] = {
            "voiced_ms": voiced_ms,
            "outcome": gate_result(available, "voice_sample_clipped" if clipped else None, overlap, turns),
        }
    return {"id": probe.id, "dataset": probe.dataset, "reference": probe.reference, **probe.source,
            "overlap_guard": overlap, "turn_guard_frames": turns, "gates": outcomes}


def realman_probes(path):
    metadata = path / METADATA
    verify_input(metadata)
    references, groups = select_recordings(metadata)
    targets = [item for group in groups.values() for item in group]
    originals, raw_sources = prepare_recordings(path, references + targets, "raw")
    mixed, noisy_sources = prepare_recordings(path, targets, "mixed_noise")
    locations = {row.filename: row for row in references + targets}
    for condition, inputs in (("raw", originals), ("mixed_noise", mixed)):
        for recording, (pcm, _) in inputs.items():
            location = locations[recording]
            yield Probe(recording, "realman_" + condition, "solo_replay", pcm, 0, pcm.size, {
                "room": location.room, "distance_cm": location.distance_cm,
                "source_archive": (raw_sources if condition == "raw" else noisy_sources)[location.room]["source"],
                "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest(),
            })


def public_probes(path, label):
    manifest, _ = read_manifest(path)
    covered = set()
    for case in manifest["cases"]:
        pcm, duration = load_audio(path.parent, case)
        segments = case["segments"]
        for start in range(0, duration - PROBE_MS + 1, PROBE_MS):
            end = start + PROBE_MS
            expected, overlap = reference_class(segments, start, end)
            present = [row for row in segments if row["start_ms"] < end and start < row["end_ms"]]
            if not present:
                expected = "reference_silence"
            elif expected == "turns_or_silence" and not overlap:
                by_speaker = Counter()
                for row in present:
                    by_speaker[row["speaker"]] += min(end, row["end_ms"]) - max(start, row["start_ms"])
                if sum(by_speaker.values()) >= MIN_VOICED_MS and sum(ms >= 250 for ms in by_speaker.values()) >= 2:
                    expected = "turns"
            group = (case["session"], expected)
            if group in covered or expected not in {"solo", "mixed", "turns", "reference_silence"}:
                continue
            covered.add(group)
            yield Probe(case["id"] + f"-{start}", label, expected, pcm, start * RATE // 1000, end * RATE // 1000, {
                "start_ms": start, "end_ms": end, "device": case["device"], "session": case["session"],
                "source_sha256": case["source_sha256"],
            })


def synthetic_noise():
    count = PROBE_MS * RATE // 1000
    rng = np.random.default_rng(31317)
    white = rng.standard_normal(count)
    frequency = np.arange(white.size // 2 + 1, dtype=np.float64)
    pink = np.fft.irfft(np.fft.rfft(white) / np.sqrt(np.maximum(frequency, 1)), n=count)
    time = np.arange(count) / RATE
    hum = sum(np.sin(2 * np.pi * frequency * time) / index for index, frequency in enumerate((60, 120, 180), 1))
    for name, samples in (("white", white), ("pink", pink), ("hum", hum)):
        for rms in (80, 400, 1200):
            pcm = np.rint(samples * rms / np.sqrt(np.mean(samples ** 2))).astype("<i2")
            yield Probe(f"{name}-{rms}", "synthetic_noise", "noise_only", pcm, 0, pcm.size, {"target_rms": rms})


def synthetic_speech(path):
    corpus = {row["id"]: row for row in json.loads(path.read_text())["cases"]}
    cached = {}
    for id, source, reference, start, end, scale in (
        ("solo", "three-turns", "solo", 1000, 4000, 1),
        ("solo-low-level", "three-turns", "solo", 1000, 4000, 0.125),
        ("turns", "three-turns", "turns", 4200, 8200, 1),
        ("mixed", "three-overlap", "mixed", 3100, 6100, 1),
    ):
        case = corpus[source]
        if source not in cached:
            cached[source], _ = load_audio(path.parent, {**case, "wav": source + ".wav"})
        pcm = cached[source]
        if scale != 1:
            pcm = np.rint(pcm.astype(np.float32) * scale).astype("<i2")
        yield Probe(id, "synthetic_speech", reference, pcm, start * RATE // 1000, end * RATE // 1000,
                    {"start_ms": start, "end_ms": end, "pcm_amplitude_scale": scale, "source_sha256": case["source_sha256"]})


def secondary_overlap(cases, label, manifest, comparison):
    data = json.loads(comparison.read_bytes())
    if data["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("The cached second overlap detector used different audio.")
    flags = {(row["id"], row["start_ms"], row["end_ms"]): row for row in data["probes"]}
    rescored = []
    for case in cases:
        if case["dataset"] != label or case["reference"] not in {"solo", "mixed"}:
            continue
        start, end = case["start_ms"], case["end_ms"]
        key = (case["id"].removesuffix(f"-{start}"), start, end)
        prediction = flags[key]
        if prediction["reference"] != case["reference"] or type(prediction["native_context_rejected"]) is not bool:
            raise ValueError("The cached overlap decision cannot be aligned to this probe.")
        reject = prediction["native_context_rejected"]
        gates = {name: {**row, "outcome": "secondary_overlap" if reject and row["outcome"] == "accepted" else row["outcome"]}
                 for name, row in case["gates"].items()}
        rescored.append({**case, "gates": gates, "secondary_overlap_guard": reject})
    return {
        "model_sha256": data["native_model_sha256"],
        "comparison_sha256": hashlib.sha256(comparison.read_bytes()).hexdigest(),
        "summary": report(rescored),
        "new_rejections": {
            gate: [row["id"] for row in rescored if row["gates"][gate]["outcome"] == "secondary_overlap"]
            for gate in GATES
        },
    }


def report(cases):
    groups = defaultdict(lambda: {gate: Counter() for gate in GATES})
    for case in cases:
        group = groups[(case["dataset"], case["reference"])]
        for gate, result in case["gates"].items():
            group[gate][result["outcome"]] += 1
    return {dataset + ":" + reference: {gate: dict(counts) for gate, counts in outcomes.items()}
            for (dataset, reference), outcomes in sorted(groups.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("realman", type=Path, help="Pinned RealMAN benchmark input directory")
    parser.add_argument("dev", type=Path, help="Local REAL-T DEV overlap manifest")
    parser.add_argument("holdout", type=Path, help="Local REAL-T EVAL2 overlap manifest")
    parser.add_argument("synthetic", type=Path, help="Local synthetic speaker corpus manifest")
    parser.add_argument("dev_overlap", type=Path, help="Cached REAL-T DEV Nemotron overlap decisions")
    parser.add_argument("holdout_overlap", type=Path, help="Cached REAL-T EVAL2 Nemotron overlap decisions")
    args = parser.parse_args()
    if PROBE_MS < MIN_SAMPLE_MS:
        raise ValueError("Diagnostic windows must meet Recorder's minimum sample length.")
    with redirect_stdout(sys.stderr):
        vad = load_fsmn()
        overlap = configured_overlap_detector()
        if overlap is None:
            raise ValueError("The pinned speaker segmentation model is required.")
        probes = [*realman_probes(args.realman), *public_probes(args.dev, "real_t_dev"),
                  *public_probes(args.holdout, "real_t_eval2"), *synthetic_speech(args.synthetic), *synthetic_noise()]
        cases = [evaluate_probe(probe, vad, overlap) for probe in probes]
    print(json.dumps({
        "status": "diagnostic",
        "fsmn_model": MODELS["vad_model"],
        "pyannote_weights_sha256": MODEL_SHA256,
        "minimum_voiced_ms": MIN_VOICED_MS,
        "minimum_active_fraction": MIN_ACTIVE_FRACTION,
        "real_t_manifest_sha256": {"dev": hashlib.sha256(args.dev.read_bytes()).hexdigest(),
                                   "eval2": hashlib.sha256(args.holdout.read_bytes()).hexdigest()},
        "summary": report(cases), "probes": cases,
        "with_cached_nemotron_overlap": {
            "dev": secondary_overlap(cases, "real_t_dev", args.dev, args.dev_overlap),
            "eval2": secondary_overlap(cases, "real_t_eval2", args.holdout, args.holdout_overlap),
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
