"""Compare short and full recordings for voiceprint overlap rejection."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import wave
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from compare_voice_overlap import predicts_overlap, read_prediction
from evaluate_voice_activity import evaluate_probe, load_fsmn, public_probes
from evaluate_voice_overlap import MIN_PROBE_MS, SAMPLE_RATE, load_audio, read_manifest, reference_class
from speaker_overlap import MIN_SPEAKER_TURN_FRAMES, MODEL_SHA256, configured_overlap_detector
from voiceprint import MAX_SAMPLE_SECONDS, SampleRejected, pcm_quality


SPLITS = {
    "dev": ("real-overlap-dev", "observed-probes.json"),
    "eval1": ("voice-trim-eval1", "trim-observed.json"),
    "eval2": ("real-overlap", "observed-probes.json"),
}
RULES = {
    "context_only": (),
    "pyannote_short": ("pyannote_short",),
    "nemotron_short": ("nemotron_short",),
    "either_short": ("pyannote_short", "nemotron_short"),
}
NEMOTRON_WEIGHTS_SHA256 = "08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1"


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def samples(start_ms, end_ms):
    return slice(start_ms * SAMPLE_RATE // 1000, end_ms * SAMPLE_RATE // 1000)


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        file.writeframes(pcm.tobytes())


def native_tracks(binary, model, waves, predictions):
    subprocess.run([
        str(binary), "diarize", str(waves), "--model", str(model), "--device", "cpu", "--preset", "v3-offline",
        "--format", "json", "--concurrency", "1", "--output-dir", str(predictions),
    ], check=True, stdin=subprocess.DEVNULL, stdout=sys.stderr, stderr=sys.stderr)
    return {path.stem: read_prediction(predictions / (path.stem + ".json")) for path in sorted(waves.glob("*.wav"))}


def collect(split, root, detector, vad, binary, model):
    folder, observed_name = SPLITS[split]
    manifest_path = root / folder / "manifest.json"
    observed_path = manifest_path.with_name(observed_name)
    manifest, manifest_hash = read_manifest(manifest_path)
    observed = json.loads(observed_path.read_bytes())
    cases = {case["id"]: case for case in manifest["cases"]}
    if (observed["version"] != 1 or observed.get("manifest_sha256", manifest_hash) != manifest_hash
            or not observed["cases"] or not observed["cases"].keys() <= cases.keys()):
        raise ValueError("Observed voiceprint candidates do not belong to this manifest.")

    fixed = []
    for probe in public_probes(manifest_path, "real_t_" + split):
        if probe.reference not in {"solo", "mixed"}:
            continue
        row = evaluate_probe(probe, vad, detector)
        fixed.append((row["id"].rsplit("-", 1)[0], row))

    windows = {(case_id, row["start_ms"], row["end_ms"]) for case_id, row in fixed}
    groups = []
    pcm_by_id = {}
    for case_id, speakers in sorted(observed["cases"].items()):
        case = cases[case_id]
        pcm, duration = load_audio(manifest_path.parent, case)
        pcm_by_id[case_id] = pcm
        for speaker, candidates in sorted(speakers.items()):
            rows = []
            for candidate in candidates or []:
                start, end = candidate["start_ms"], candidate["end_ms"]
                if not (type(start) is type(end) is int and 0 <= start < end <= duration
                        and MIN_PROBE_MS <= end - start <= MAX_SAMPLE_SECONDS * 1000):
                    raise ValueError("An observed candidate has an invalid range.")
                key = (case_id, start, end)
                reference, overlap = reference_class(case["segments"], start, end)
                row = {"start_ms": start, "end_ms": end, "reference": reference, "reference_overlap_ms": overlap}
                try:
                    voiced_ms, quality = pcm_quality(pcm[samples(start, end)])
                except SampleRejected as failure:
                    row["quality_error"] = failure.code
                else:
                    row["score"] = voiced_ms * quality
                    windows.add(key)
                rows.append(row)
            groups.append({"id": case_id, "speaker": speaker, "candidates": rows})

    keys = sorted(windows)
    for case_id in sorted({key[0] for key in keys} - pcm_by_id.keys()):
        pcm_by_id[case_id], _ = load_audio(manifest_path.parent, cases[case_id])

    with tempfile.TemporaryDirectory(prefix="recorder-overlap-views-") as directory:
        full_dir, short_dir = (Path(directory) / name for name in ("full", "short"))
        full_dir.mkdir()
        short_dir.mkdir()
        for case_id in sorted({key[0] for key in keys}):
            write_wav(full_dir / f"{case_id}.wav", pcm_by_id[case_id])
        short_names = {}
        for case_id, start, end in keys:
            name = f"{case_id}-{start}-{end}"
            short_names[(case_id, start, end)] = name
            write_wav(short_dir / f"{name}.wav", pcm_by_id[case_id][samples(start, end)])
        full = native_tracks(binary, model, full_dir, Path(directory) / "full-predictions")
        short = native_tracks(binary, model, short_dir, Path(directory) / "short-predictions")

    decisions = {}
    for case_id, start, end in keys:
        key = (case_id, start, end)
        pcm = pcm_by_id[case_id]
        clip = samples(start, end)
        overlap, turn_frames = detector.probe_activity(pcm, clip.start, clip.stop)
        decisions[key] = {
            "pyannote_context": overlap, "pyannote_turn_frames": turn_frames,
            "nemotron_context": predicts_overlap(full[case_id], start, end),
            "pyannote_short": detector.has_overlap(pcm[clip]),
            "nemotron_short": predicts_overlap(short[short_names[key]], 0, end - start),
        }
    fixed_results = [{**row, **decisions[(case_id, row["start_ms"], row["end_ms"])]} for case_id, row in fixed]
    for group in groups:
        for row in group["candidates"]:
            if "score" in row:
                row.update(decisions[(group["id"], row["start_ms"], row["end_ms"])])
    return {
        "dataset": manifest["dataset"], "revision": manifest["dataset_revision"], "manifest_sha256": manifest_hash,
        "observed_sha256": file_digest(observed_path), "sessions": sorted({row["session"] for row in cases.values()}),
        "source_sha256": {case_id: cases[case_id]["source_sha256"] for case_id in sorted(pcm_by_id)},
        "fixed_windows": fixed_results, "actual_candidates": groups,
    }


def rejected(row, extra):
    return (row["pyannote_context"] or row["nemotron_context"]
            or row["pyannote_turn_frames"] >= MIN_SPEAKER_TURN_FRAMES or any(row[field] for field in extra))


def calculate(data, extra, activity_gate):
    fixed = Counter(solo=0, solo_allowed=0, mixed=0, mixed_allowed=0)
    decisions = []
    for row in data["fixed_windows"]:
        kind = row["reference"]
        fixed[kind] += 1
        if row["gates"][activity_gate]["outcome"] == "accepted" and not rejected(row, extra):
            fixed[kind + "_allowed"] += 1
            decisions.append(row["id"])
    selected = Counter(mixed=0, solo=0, brief_overlap=0, turns_or_silence=0, no_candidate=0)
    selections = []
    for group in data["actual_candidates"]:
        best = max((row for row in group["candidates"] if "score" in row and not rejected(row, extra)),
                   key=lambda row: row["score"], default=None)
        selected[best["reference"] if best else "no_candidate"] += 1
        if best:
            selections.append([group["id"], group["speaker"], best["start_ms"], best["end_ms"], best["reference"]])
    return {"fixed": dict(fixed), "selected": dict(selected), "allowed_ids": decisions, "selected_intervals": selections}


def improvement(baseline, variant):
    old, new = baseline["selected"], variant["selected"]
    old_fixed, new_fixed = baseline["fixed"], variant["fixed"]
    preserves = (new["mixed"] <= old["mixed"] and new["solo"] >= old["solo"]
                 and new_fixed["mixed_allowed"] <= old_fixed["mixed_allowed"]
                 and new_fixed["solo_allowed"] >= old_fixed["solo_allowed"])
    reduces_mixed = new["mixed"] < old["mixed"] or new_fixed["mixed_allowed"] < old_fixed["mixed_allowed"]
    return preserves, reduces_mixed


def choose_on_dev(options):
    baseline = options["context_only"]
    admissible = [name for name, variant in options.items() if all(improvement(baseline, variant))]
    return min(admissible, key=lambda name: (options[name]["selected"]["mixed"], options[name]["fixed"]["mixed_allowed"],
                                             len(RULES[name]), name), default="context_only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--native-binary", type=Path, required=True)
    parser.add_argument("--native-model", type=Path, required=True)
    parser.add_argument("--dev-report", type=Path)
    args = parser.parse_args()
    if (args.split == "dev") == bool(args.dev_report):
        parser.error("DEV freezes the selection rule. EVAL1 and EVAL2 require its report.")
    model_digest = file_digest(args.native_model)
    if model_digest != NEMOTRON_WEIGHTS_SHA256:
        parser.error("Unexpected Nemotron weights.")
    fingerprints = {"native_model_sha256": model_digest, "native_binary_sha256": file_digest(args.native_binary),
                    "pyannote_weights_sha256": MODEL_SHA256, "source_sha256": file_digest(Path(__file__))}
    dev = json.loads(args.dev_report.read_bytes()) if args.dev_report else None
    if dev and (dev["split"] != "dev" or dev["fingerprints"] != fingerprints):
        parser.error("DEV used a different protocol or model.")

    with redirect_stdout(sys.stderr):
        overlap = configured_overlap_detector()
        if overlap is None:
            parser.error("The pinned Pyannote segmentation model is required.")
        data = collect(args.split, args.verification, overlap, load_fsmn(), args.native_binary.resolve(),
                       args.native_model.resolve())
    if dev and (set(dev["data"]["sessions"]) & set(data["sessions"])
                or set(dev["data"]["source_sha256"].values()) & set(data["source_sha256"].values())):
        parser.error("Holdout sessions or audio overlap DEV.")

    options = {name: calculate(data, extra, "intersection") for name, extra in RULES.items()}
    chosen = dev["chosen"] if dev else choose_on_dev(options)
    report = {
        "split": args.split, "status": "diagnostic", "fingerprints": fingerprints, "chosen": chosen,
        "selection": options,
        "pcm_fixed_control": {name: calculate(data, extra, "pcm")["fixed"] for name, extra in RULES.items()},
        "criteria": dict(zip(("preserves_solo_and_does_not_increase_mixed", "reduces_mixed"),
                             improvement(options["context_only"], options[chosen]), strict=True)),
        "data": data,
    }
    if args.dev_report:
        report["dev_report_sha256"] = file_digest(args.dev_report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
