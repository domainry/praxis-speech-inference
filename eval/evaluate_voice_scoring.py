"""Offline leak-free benchmark comparing raw cosine, TTA, AS-Norm, multi-model fusion, and QMF."""

import argparse
import json
import math
from pathlib import Path
import tempfile
import wave

import numpy as np

from voice_scoring import (
    UtteranceQuality,
    adaptive_s_norm_scores,
    aggregate_contact_scores,
    apply_qmf_calibrator,
    estimate_pcm_snr_db,
    extract_tta_embedding,
    fit_qmf_calibrator,
    fuse_model_scores,
    normalize_vector,
    qmf_feature_vector,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "data/verification/cross-day-smiip/manifest.json"
DEFAULT_COHORT_DIRS = (
    PROJECT_ROOT / "data/verification/real-overlap-dev/wav",
)
MODELS = {
    "campplus-zh": PROJECT_ROOT / "data/models/spk_model-v2.0.2",
    "campplus-zh-en": PROJECT_ROOT / "data/models/spk_model-campplus-zh-en-v1.0.0",
    "eres2net-v2": PROJECT_ROOT / "data/models/spk_model-eres2netv2-v1.0.2",
}


def read_wav_pcm(path):
    with wave.open(str(path), "rb") as sound:
        if sound.getnchannels() != 1 or sound.getsampwidth() != 2 or sound.getframerate() != 16000:
            raise ValueError(f"Expected 16 kHz mono PCM16 WAV: {path}")
        return np.frombuffer(sound.readframes(sound.getnframes()), dtype="<i2")


def write_wav_pcm(path, pcm):
    with wave.open(str(path), "wb") as sound:
        sound.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        sound.writeframes(pcm.tobytes())


class _ERes2NetV2Wrapper:
    def __init__(self, model_dir):
        import torch
        from funasr.models.eres2net.eres2netv2 import ERes2NetV2

        self._torch = torch
        self._model = ERes2NetV2(feat_dim=80, embedding_size=192, baseWidth=26, scale=2, expansion=2)
        ckpt = Path(model_dir) / "pretrained_eres2netv2.ckpt"
        state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        self._model.load_state_dict(state, strict=True)
        self._model.eval()

    def embed_pcm(self, pcm):
        import torchaudio

        wav = self._torch.from_numpy(np.asarray(pcm, dtype=np.float32)).unsqueeze(0)
        fbank = torchaudio.compliance.kaldi.fbank(wav, num_mel_bins=80, sample_frequency=16000, dither=0.0)
        fbank = fbank - fbank.mean(dim=0, keepdim=True)
        with self._torch.no_grad():
            emb = self._model(fbank.unsqueeze(0)).squeeze(0).cpu().numpy()
        return np.asarray(emb, dtype=np.float64).reshape(-1)


def load_speaker_model(model_dir):
    if (Path(model_dir) / "pretrained_eres2netv2.ckpt").is_file():
        return _ERes2NetV2Wrapper(model_dir)
    from funasr import AutoModel

    return AutoModel(
        model=str(model_dir),
        device="cpu",
        ncpu=4,
        trust_remote_code=False,
        disable_update=True,
        disable_pbar=True,
        disable_log=True,
        log_level="ERROR",
    )


def raw_embedding(model, pcm):
    if isinstance(model, _ERes2NetV2Wrapper):
        return model.embed_pcm(pcm)
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        write_wav_pcm(tmp.name, pcm)
        out = model.generate(input=tmp.name)
    raw = out[0]["spk_embedding"]
    if hasattr(raw, "detach"):
        raw = raw.detach().cpu().numpy()
    return np.asarray(raw, dtype=np.float64).reshape(-1)


def build_cohort_pcms(cohort_dirs, *, chunk_s=4.0, max_chunks_per_file=12):
    chunk_samples = int(chunk_s * 16000)
    chunks = []
    for directory in cohort_dirs:
        if not directory.is_dir():
            continue
        for wav_path in sorted(directory.rglob("*.wav")):
            try:
                pcm = read_wav_pcm(wav_path)
            except (ValueError, wave.Error):
                continue
            count = 0
            for start in range(0, pcm.size - chunk_samples + 1, chunk_samples):
                segment = pcm[start:start + chunk_samples]
                rms = float(np.sqrt(np.mean(segment.astype(np.float64) ** 2)))
                if rms < 250.0:
                    continue
                chunks.append(segment)
                count += 1
                if count >= max_chunks_per_file:
                    break
    return chunks


def compute_eer(known_scores, unknown_scores):
    if not known_scores or not unknown_scores:
        return None
    k = np.asarray(known_scores, dtype=np.float64)
    u = np.asarray(unknown_scores, dtype=np.float64)
    thresholds = np.unique(np.concatenate([k, u]))
    best_diff = 2.0
    eer = 1.0
    for thr in thresholds:
        far = float(np.mean(u >= thr))
        frr = float(np.mean(k < thr))
        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            eer = 0.5 * (far + frr)
    return round(eer, 6)


def evaluate_method(name, probe_records, *, split_filter=None):
    rows = [r for r in probe_records if split_filter is None or r["split"] == split_filter]
    known = [r for r in rows if r["is_known"]]
    unknown = [r for r in rows if not r["is_known"]]

    top1_correct = sum(1 for r in known if r["top_contact"] == r["speaker"])
    known_correct_scores = [r["score"] for r in known if r["top_contact"] == r["speaker"]]
    known_all_scores = [r["score"] if r["top_contact"] == r["speaker"] else -1e9 for r in known]
    unknown_scores = [r["score"] for r in unknown]

    max_unknown = max(unknown_scores) if unknown_scores else -1e9
    min_known_correct = min(known_correct_scores) if known_correct_scores else -1e9
    zero_far_recall = sum(1 for s in known_all_scores if s > max_unknown)
    separation_margin = (min_known_correct - max_unknown) if (known_correct_scores and unknown_scores) else None

    return {
        "method": name,
        "split": split_filter or "all_eval",
        "known_total": len(known),
        "unknown_total": len(unknown),
        "top1_correct": top1_correct,
        "top1_rate": round(top1_correct / len(known), 4) if known else None,
        "zero_far_correct": zero_far_recall,
        "zero_far_recall": round(zero_far_recall / len(known), 4) if known else None,
        "eer": compute_eer(known_all_scores, unknown_scores),
        "min_known_score": round(min_known_correct, 4) if known_correct_scores else None,
        "max_unknown_score": round(max_unknown, 4) if unknown_scores else None,
        "separation_margin": round(separation_margin, 4) if separation_margin is not None else None,
    }


def run_benchmark(manifest_path, cohort_dirs, output_path=None):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    base_dir = Path(manifest_path).parent
    cases = manifest["cases"]

    enrolled_speakers = sorted({c["speaker"] for c in cases if c["split"] == "enrollment"})
    cohort_pcms = build_cohort_pcms(cohort_dirs)

    # Load models once and extract embeddings for all clips + cohort.
    active_models = {name: path for name, path in MODELS.items() if path.is_dir()}
    models = {name: load_speaker_model(path) for name, path in active_models.items()}

    cohort_embeddings = {}
    for model_name, model in models.items():
        vecs = [normalize_vector(raw_embedding(model, pcm))[0] for pcm in cohort_pcms]
        cohort_embeddings[model_name] = np.stack(vecs, axis=0) if vecs else None

    clip_cache = {}
    for case in cases:
        for rel in case["clips"]:
            if rel in clip_cache:
                continue
            pcm = read_wav_pcm(base_dir / rel)
            snr_db = estimate_pcm_snr_db(pcm)
            duration_s = pcm.size / 16000.0
            per_model = {}
            for model_name, model in models.items():
                raw_vec = raw_embedding(model, pcm)
                unit_vec, pre_norm = normalize_vector(raw_vec)
                tta_vec, _, tta_windows = extract_tta_embedding(pcm, lambda p, m=model: raw_embedding(m, p))
                per_model[model_name] = {
                    "unit": unit_vec,
                    "tta": tta_vec,
                    "quality": UtteranceQuality(duration_s=duration_s, snr_db=snr_db, pre_norm=pre_norm),
                    "tta_windows": tta_windows,
                }
            clip_cache[rel] = per_model

    # Build single-enrollment (first Day-0 clip) and multi-enrollment (all Day-0 clips) galleries.
    single_enroll = []
    multi_enroll = []
    for case in cases:
        if case["split"] != "enrollment":
            continue
        single_enroll.append((case["speaker"], case["clips"][0]))
        for rel in case["clips"]:
            multi_enroll.append((case["speaker"], rel))

    eval_cases = [c for c in cases if c["split"] in ("calibration", "validation")]

    def score_all(model_names, *, use_tta=False, use_as_norm=False, use_multi=False, agg_mode="max", top_k=50):
        gallery_items = multi_enroll if use_multi else single_enroll
        contact_ids = [spk for spk, _ in gallery_items]
        vec_key = "tta" if use_tta else "unit"

        records = []
        for case in eval_cases:
            # Evaluate each case using its first clip (matching SMIIP-TV protocol).
            probe_rel = case["clips"][0]
            per_model_scores = {}
            probe_stds = []
            gallery_stds_list = []

            for model_name in model_names:
                probe_vec = clip_cache[probe_rel][model_name][vec_key]
                gallery_mat = np.stack([clip_cache[rel][model_name][vec_key] for _, rel in gallery_items], axis=0)
                if use_as_norm and cohort_embeddings[model_name] is not None:
                    res = adaptive_s_norm_scores(
                        probe_vec,
                        gallery_mat,
                        cohort_embeddings[model_name],
                        top_k=min(top_k, cohort_embeddings[model_name].shape[0]),
                    )
                    per_model_scores[model_name] = res["scores"]
                    probe_stds.append(res["probe_cohort_std"])
                    gallery_stds_list.append(res["gallery_cohort_stds"])
                else:
                    per_model_scores[model_name] = np.clip(gallery_mat @ probe_vec, -1.0, 1.0)
                    probe_stds.append(0.0)
                    gallery_stds_list.append(np.zeros(len(gallery_items), dtype=np.float64))

            fused = fuse_model_scores(per_model_scores)
            agg = aggregate_contact_scores(fused, contact_ids, mode=agg_mode)

            # Collect QMF features for the winning gallery item of each contact.
            best_idx = int(np.argmax(fused))
            best_rel = gallery_items[best_idx][1]
            primary = model_names[0]
            enroll_q = clip_cache[best_rel][primary]["quality"]
            probe_q = clip_cache[probe_rel][primary]["quality"]
            avg_probe_std = float(np.mean(probe_stds))
            avg_gallery_std = float(np.mean([stds[best_idx] for stds in gallery_stds_list]))
            qmf_feat = qmf_feature_vector(agg["top_score"], enroll_q, probe_q, avg_gallery_std, avg_probe_std)

            records.append({
                "id": case["id"],
                "speaker": case["speaker"],
                "split": case["split"],
                "is_known": case["speaker"] in enrolled_speakers,
                "top_contact": agg["top_contact"],
                "score": agg["top_score"],
                "margin": agg["margin"],
                "qmf_features": qmf_feat,
            })
        return records

    configs = [
        ("1_campplus_zh_raw_single", ["campplus-zh"], dict(use_tta=False, use_as_norm=False, use_multi=False)),
        ("1b_campplus_zh_asnorm_single", ["campplus-zh"], dict(use_tta=False, use_as_norm=True, use_multi=False)),
        ("2_campplus_zhen_raw_single", ["campplus-zh-en"], dict(use_tta=False, use_as_norm=False, use_multi=False)),
        ("2b_eres2netv2_raw_single", ["eres2net-v2"], dict(use_tta=False, use_as_norm=False, use_multi=False)),
        ("2c_eres2netv2_asnorm_single", ["eres2net-v2"], dict(use_tta=False, use_as_norm=True, use_multi=False)),
        ("3_ensemble2_raw_single", ["campplus-zh", "campplus-zh-en"], dict(use_tta=False, use_as_norm=False, use_multi=False)),
        ("5_ensemble2_asnorm_single", ["campplus-zh", "campplus-zh-en"], dict(use_tta=False, use_as_norm=True, use_multi=False)),
        ("6_ensemble3_asnorm_single", ["campplus-zh", "campplus-zh-en", "eres2net-v2"], dict(use_tta=False, use_as_norm=True, use_multi=False)),
        ("7_ensemble3_asnorm_multi", ["campplus-zh", "campplus-zh-en", "eres2net-v2"], dict(use_tta=False, use_as_norm=True, use_multi=True, agg_mode="max")),
        ("8_ensemble3_tta_asnorm_multi", ["campplus-zh", "campplus-zh-en", "eres2net-v2"], dict(use_tta=True, use_as_norm=True, use_multi=True, agg_mode="mean")),
    ]
    configs = [(n, ms, kw) for n, ms, kw in configs if all(m in models for m in ms)]

    summaries = []
    qmf_summary = None
    for name, model_names, kwargs in configs:
        recs = score_all(model_names, **kwargs)
        summaries.append(evaluate_method(name, recs))
        summaries.append(evaluate_method(name, recs, split_filter="validation"))
        if name == "8_ensemble3_tta_asnorm_multi":
            cal_recs = [r for r in recs if r["split"] == "calibration"]
            val_recs = [r for r in recs if r["split"] == "validation"]
            cal_X = [r["qmf_features"] for r in cal_recs]
            cal_y = [1 if (r["is_known"] and r["top_contact"] == r["speaker"]) else 0 for r in cal_recs]
            if len(set(cal_y)) == 2 and len(cal_y) >= 4:
                calibrator = fit_qmf_calibrator(cal_X, cal_y, l2=1.0)
                qmf_val = []
                for r in val_recs:
                    qmf_val.append(dict(r, score=apply_qmf_calibrator(calibrator, r["qmf_features"])))
                qmf_summary = {
                    "calibrator": calibrator,
                    "validation": evaluate_method("8_ensemble_tta_asnorm_multi_qmf", qmf_val, split_filter="validation"),
                }

    report = {
        "manifest": str(manifest_path),
        "cohort_chunks": len(cohort_pcms),
        "enrolled_speakers": enrolled_speakers,
        "results": summaries,
        "qmf_heldout": qmf_summary,
    }
    if output_path:
        Path(output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = run_benchmark(args.manifest, DEFAULT_COHORT_DIRS, args.output)
    print(f"Cohort chunks: {report['cohort_chunks']} (disjoint REAL-T speakers)")
    for row in report["results"]:
        if row["split"] == "all_eval":
            print(f"[ALL ] {row['method']:30s} top1={row['top1_correct']}/{row['known_total']} "
                  f"0-FAR={row['zero_far_correct']}/{row['known_total']} ({row['zero_far_recall']}) "
                  f"EER={row['eer']} margin={row['separation_margin']}")
    print("--- Held-out Validation (Day 14 & Day 30) ---")
    for row in report["results"]:
        if row["split"] == "validation":
            print(f"[VAL ] {row['method']:30s} top1={row['top1_correct']}/{row['known_total']} "
                  f"0-FAR={row['zero_far_correct']}/{row['known_total']} ({row['zero_far_recall']}) "
                  f"EER={row['eer']} margin={row['separation_margin']}")
    if report["qmf_heldout"]:
        row = report["qmf_heldout"]["validation"]
        print(f"[VAL ] {row['method']:30s} top1={row['top1_correct']}/{row['known_total']} "
              f"0-FAR={row['zero_far_correct']}/{row['known_total']} ({row['zero_far_recall']}) "
              f"EER={row['eer']} margin={row['separation_margin']}")


if __name__ == "__main__":
    main()
