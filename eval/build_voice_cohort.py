"""Build a model-pinned read-only AS-Norm cohort (.npz) from independent background WAV files."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate_voice_scoring import build_cohort_pcms, load_speaker_model, raw_embedding
from models import DUAL_SPEAKER_IDENTITY, MODEL_DIR, SPEAKER_SNAPSHOTS
from voice_scoring import normalize_matrix, normalize_vector


def build_cohort(model_key, wav_dirs, output_path, *, labeled_wav_dirs=None, chunk_s=4.0, max_chunks_per_file=12):
    if model_key != "campplus-dual" and model_key not in SPEAKER_SNAPSHOTS:
        raise ValueError(f"Unsupported speaker model key: {model_key}")
    if model_key == "campplus-dual":
        model_id, revision = DUAL_SPEAKER_IDENTITY
    else:
        snapshot = SPEAKER_SNAPSHOTS[model_key]
        model_id, revision = snapshot.identity
        model_dir = MODEL_DIR / snapshot.directory

    chunks = []
    languages = []
    for wav_dir in wav_dirs:
        extracted = build_cohort_pcms([wav_dir], chunk_s=chunk_s, max_chunks_per_file=max_chunks_per_file)
        chunks.extend(extracted)
    if labeled_wav_dirs:
        for lang, wav_dir in labeled_wav_dirs:
            extracted = build_cohort_pcms([wav_dir], chunk_s=chunk_s, max_chunks_per_file=max_chunks_per_file)
            chunks.extend(extracted)
            languages.extend([lang] * len(extracted))
        if wav_dirs and languages:
            raise ValueError("Do not mix unlabeled --wav-dir with --labeled-wav-dir")
    if len(chunks) < 2:
        raise ValueError("Need at least 2 active speech chunks to build a voice cohort")

    if model_key == "campplus-dual":
        m1 = load_speaker_model(MODEL_DIR / SPEAKER_SNAPSHOTS["campplus-zh"].directory)
        m2 = load_speaker_model(MODEL_DIR / SPEAKER_SNAPSHOTS["campplus-zh-en"].directory)
        combined = []
        for pcm in chunks:
            u1, _ = normalize_vector(raw_embedding(m1, pcm))
            u2, _ = normalize_vector(raw_embedding(m2, pcm))
            combined.append(np.concatenate([u1, u2]) / np.sqrt(2.0))
        matrix = normalize_matrix(np.stack(combined, axis=0)).astype(np.float32)
    else:
        model = load_speaker_model(model_dir)
        raw_vectors = [raw_embedding(model, pcm) for pcm in chunks]
        matrix = normalize_matrix(np.stack(raw_vectors, axis=0)).astype(np.float32)
    digest = hashlib.sha256(np.ascontiguousarray(matrix, dtype=np.float32).tobytes()).hexdigest()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    archive_fields = {
        "vectors": matrix,
        "model": np.array(model_id),
        "revision": np.array(revision),
        "sha256": np.array(digest),
    }
    if languages:
        archive_fields["languages"] = np.array(languages)
    np.savez(str(out), **archive_fields)
    summary = {
        "output": str(out),
        "model_key": model_key,
        "model": model_id,
        "revision": revision,
        "count": int(matrix.shape[0]),
        "dimensions": int(matrix.shape[1]),
        "languages": sorted(set(languages)),
        "sha256": digest,
        "chunk_s": chunk_s,
    }
    return summary


def _parse_labeled_dir(spec):
    if "=" not in spec:
        raise argparse.ArgumentTypeError("Expected LANG=PATH (e.g. ja=/path/to/ja_wavs)")
    lang, path = spec.split("=", 1)
    lang = lang.strip().casefold()
    if not lang or not path.strip():
        raise argparse.ArgumentTypeError("Expected non-empty LANG=PATH")
    return lang, Path(path.strip())


def main():
    parser = argparse.ArgumentParser(description="Build a model-pinned AS-Norm voice cohort (.npz).")
    parser.add_argument("--model", default="campplus-zh", choices=sorted([*SPEAKER_SNAPSHOTS.keys(), "campplus-dual"]))
    parser.add_argument("--wav-dir", action="append", default=[], type=Path)
    parser.add_argument("--labeled-wav-dir", action="append", default=[], type=_parse_labeled_dir,
                        help="Language-labeled WAV directory (e.g. zh=/path/zh en=/path/en ja=/path/ja) for NAP + AS-Norm.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-s", type=float, default=4.0)
    parser.add_argument("--max-chunks-per-file", type=int, default=12)
    args = parser.parse_args()
    if not args.wav_dir and not args.labeled_wav_dir:
        parser.error("Provide at least one --wav-dir or --labeled-wav-dir")
    summary = build_cohort(
        args.model,
        args.wav_dir,
        args.output,
        labeled_wav_dirs=args.labeled_wav_dir,
        chunk_s=args.chunk_s,
        max_chunks_per_file=args.max_chunks_per_file,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
