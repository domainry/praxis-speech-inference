"""Benchmark WeSpeaker ResNet293-LM + CAM++ heterogeneous ensemble + noise-augmented multilingual AS-Norm
across ALL hard scenarios:
1. 30-speaker large gallery vs 10 unknowns (LibriSpeech test-other + clean)
2. AMI far-field conference room (full, 2.5s, 1.5s, 10 dB chatter, 5 dB chatter)
3. SMIIP-TV 30-day Chinese cross-day verification
"""

import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torchaudio

from evaluate_stress_scenarios import mix_at_snr
from evaluate_voice_scoring import MODELS, build_cohort_pcms, compute_eer, load_speaker_model, raw_embedding, read_wav_pcm
from voice_scoring import (
    adaptive_s_norm_scores,
    aggregate_contact_scores,
    fuse_model_scores,
    normalize_matrix,
    normalize_vector,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESNET293_ONNX = PROJECT_ROOT / "data/models/spk_model-wespeaker-resnet293-lm/voxceleb_resnet293_LM.onnx"
STRESS_ROOT = PROJECT_ROOT / "data/verification/stress-scenarios"
AMI_ROOT = PROJECT_ROOT / "data/verification/ami-meeting-sdm"
SMIIP_ROOT = PROJECT_ROOT / "data/verification/cross-day-smiip"
COHORT_WAV_ROOT = PROJECT_ROOT / "data/verification/multilingual-public/balanced-cohort-wav"
ZH_COHORT_DIR = PROJECT_ROOT / "data/verification/real-overlap-dev/wav"


class ResNet293Extractor:
    def __init__(self, onnx_path=RESNET293_ONNX):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._in_name = self._sess.get_inputs()[0].name
        self._out_name = self._sess.get_outputs()[0].name

    def embed(self, pcm):
        wav = torch.from_numpy(np.asarray(pcm, dtype=np.float32)).unsqueeze(0)
        fbank = torchaudio.compliance.kaldi.fbank(
            wav, num_mel_bins=80, frame_length=25, frame_shift=10, sample_frequency=16000, dither=0.0, window_type="hamming"
        )
        fbank = fbank - fbank.mean(dim=0, keepdim=True)
        feats = fbank.unsqueeze(0).numpy().astype(np.float32)
        emb = self._sess.run([self._out_name], {self._in_name: feats})[0].reshape(-1)
        return normalize_vector(emb)[0]


def build_noise_augmented_cohort_pcms():
    """Build a diverse cohort containing BOTH clean AND far-field noisy speech across ZH, EN, JA."""
    noise_wavs = sorted(ZH_COHORT_DIR.glob("*.wav"))
    # Use the LAST noise file (different from noise_wavs[0] used in AMI stress mixing!) for zero noise leakage!
    aug_noise = read_wav_pcm(noise_wavs[-1])

    zh_chunks = build_cohort_pcms([ZH_COHORT_DIR], chunk_s=4.0, max_chunks_per_file=2)[:120]
    en_clean = build_cohort_pcms([COHORT_WAV_ROOT / "en"], chunk_s=3.0, max_chunks_per_file=1)[:100]
    ja_clean = build_cohort_pcms([COHORT_WAV_ROOT / "ja"], chunk_s=3.0, max_chunks_per_file=1)[:80]

    # Add far-field chatter-augmented copies of EN & JA so AS-Norm models noisy/far-field impostor distributions!
    en_noisy = [mix_at_snr(p, aug_noise, 10.0 if i % 2 == 0 else 15.0) for i, p in enumerate(en_clean[:60])]
    ja_noisy = [mix_at_snr(p, aug_noise, 10.0 if i % 2 == 0 else 15.0) for i, p in enumerate(ja_clean[:40])]
    return zh_chunks + en_clean + en_noisy + ja_clean + ja_noisy


def score_dataset(gallery, tests, enrolled_set, cohorts, *, weights, use_asnorm=True, top_k=60):
    contacts = [spk for spk, _ in gallery]
    known_scores, unknown_scores = [], []
    top1_ok, known_total = 0, 0

    for spk, probe_embs in tests:
        per_model = {}
        for m_name, w in weights.items():
            if w <= 0:
                continue
            p_vec = probe_embs[m_name]
            g_mat = np.stack([g_embs[m_name] for _, g_embs in gallery], axis=0)
            if use_asnorm:
                per_model[m_name] = adaptive_s_norm_scores(p_vec, g_mat, cohorts[m_name], top_k=min(top_k, len(cohorts[m_name])))["scores"]
            else:
                per_model[m_name] = np.clip(g_mat @ p_vec, -1.0, 1.0)
        active_weights = {m: w for m, w in weights.items() if w > 0}
        fused = fuse_model_scores(per_model, weights=active_weights)
        agg = aggregate_contact_scores(fused, contacts, mode="max")
        if spk in enrolled_set:
            known_total += 1
            if agg["top_contact"] == spk:
                top1_ok += 1
                known_scores.append(agg["top_score"])
            else:
                known_scores.append(-1e9)
        else:
            unknown_scores.append(agg["top_score"])

    max_unk = max(unknown_scores) if unknown_scores else -1e9
    zero_far = sum(1 for s in known_scores if s > max_unk)
    min_known = min(known_scores) if known_scores else -1e9
    return {
        "top1": f"{top1_ok}/{known_total}",
        "top1_rate": round(top1_ok / max(known_total, 1), 4),
        "zero_far": f"{zero_far}/{known_total}",
        "zero_far_recall": round(zero_far / max(known_total, 1), 4),
        "eer": compute_eer(known_scores, unknown_scores),
        "margin": round(min_known - max_unk, 4) if min_known > -1e8 else None,
    }


def main():
    r293 = ResNet293Extractor()
    m_zh = load_speaker_model(MODELS["campplus-zh"])
    m_zhen = load_speaker_model(MODELS["campplus-zh-en"])

    def embed_all(pcm):
        return {
            "resnet293": r293.embed(pcm),
            "campplus-zh": normalize_vector(raw_embedding(m_zh, pcm))[0],
            "campplus-zh-en": normalize_vector(raw_embedding(m_zhen, pcm))[0],
        }

    cohort_pcms = build_noise_augmented_cohort_pcms()
    print(f"Extracting noise-augmented multilingual cohort ({len(cohort_pcms)} chunks)...")
    cohort_vecs = {"resnet293": [], "campplus-zh": [], "campplus-zh-en": []}
    for pcm in cohort_pcms:
        e = embed_all(pcm)
        for k in cohort_vecs:
            cohort_vecs[k].append(e[k])
    cohorts = {k: normalize_matrix(np.stack(v, axis=0)) for k, v in cohort_vecs.items()}

    # Save the ResNet293 noise-augmented multilingual cohort for production use!
    r293_cohort_path = PROJECT_ROOT / "data/verification/multilingual-public/cohort-resnet293-multilingual-noisy.npz"
    np.savez(
        str(r293_cohort_path),
        vectors=cohorts["resnet293"].astype(np.float32),
        model=np.array("Wespeaker/wespeaker-voxceleb-resnet293-LM"),
        revision=np.array("main"),
    )

    modes = [
        ("resnet293_raw", {"resnet293": 1.0}, False),
        ("resnet293_asnorm", {"resnet293": 1.0}, True),
        ("ensemble_r293_campplus_asnorm", {"resnet293": 0.6, "campplus-zh-en": 0.25, "campplus-zh": 0.15}, True),
    ]

    summary = {}

    # 1. 30-speaker large gallery vs 10 unknowns
    m40 = json.loads((STRESS_ROOT / "gallery40-manifest.json").read_text(encoding="utf-8"))
    emb40 = {r["wav"]: embed_all(read_wav_pcm(STRESS_ROOT / r["wav"])) for r in m40["entries"]}
    gal40 = [(r["speaker"], emb40[r["wav"]]) for r in m40["entries"] if r["role"] == "enrolled" and r["split"] == "enroll"]
    test40 = [(r["speaker"], emb40[r["wav"]]) for r in m40["entries"] if r["split"] == "test"]
    enr40 = set(m40["enrolled_speakers"])
    summary["gallery40"] = {name: score_dataset(gal40, test40, enr40, cohorts, weights=w, use_asnorm=an) for name, w, an in modes}

    # 2. AMI Far-field (Full, 2.5s, 1.5s, 10 dB, 5 dB)
    ami = json.loads((AMI_ROOT / "manifest.json").read_text(encoding="utf-8"))
    noise_pcm = read_wav_pcm(sorted(ZH_COHORT_DIR.glob("*.wav"))[0])
    ami_gal = [(r["speaker"], embed_all(read_wav_pcm(AMI_ROOT / r["wav"])))
               for r in ami["entries"] if r["role"] == "enrolled" and r["split"] == "enroll"]
    ami_enr = set(ami["enrolled_speakers"])
    ami_test_rows = [r for r in ami["entries"] if r["split"] == "test"]

    for cond_name, fn in (
        ("ami_full", lambda p: p),
        ("ami_short_2.5s", lambda p: p[:min(p.size, int(2.5 * 16000))]),
        ("ami_short_1.5s", lambda p: p[:min(p.size, int(1.5 * 16000))]),
        ("ami_snr_10db_chatter", lambda p: mix_at_snr(p, noise_pcm, 10.0)),
        ("ami_snr_5db_chatter", lambda p: mix_at_snr(p, noise_pcm, 5.0)),
    ):
        tests = [(r["speaker"], embed_all(fn(read_wav_pcm(AMI_ROOT / r["wav"])))) for r in ami_test_rows]
        summary[cond_name] = {name: score_dataset(ami_gal, tests, ami_enr, cohorts, weights=w, use_asnorm=an) for name, w, an in modes}

    # 3. SMIIP-TV 30-day Chinese Cross-Day
    smiip = json.loads((SMIIP_ROOT / "manifest.json").read_text(encoding="utf-8"))
    smiip_enr = {c["speaker"] for c in smiip["cases"] if c["split"] == "enrollment"}
    smiip_gal = [(c["speaker"], embed_all(read_wav_pcm(SMIIP_ROOT / rel)))
                 for c in smiip["cases"] if c["split"] == "enrollment" for rel in c["clips"]]
    smiip_tests = [(c["speaker"], embed_all(read_wav_pcm(SMIIP_ROOT / c["clips"][0])))
                   for c in smiip["cases"] if c["split"] in ("calibration", "validation")]
    summary["smiip_zh_crossday"] = {name: score_dataset(smiip_gal, smiip_tests, smiip_enr, cohorts, weights=w, use_asnorm=an) for name, w, an in modes}

    out_path = STRESS_ROOT / "resnet293-stress-report.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for suite, rows in summary.items():
        print(f"\n=== {suite} ===")
        for name, res in rows.items():
            print(f"  {name:32s} top1={res['top1']:6s} 0-FAR={res['zero_far']:6s} ({res['zero_far_recall']}) EER={res['eer']} margin={res['margin']}")


if __name__ == "__main__":
    main()
