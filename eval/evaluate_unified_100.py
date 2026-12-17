"""Verify a SINGLE unified multi-architecture ensemble (ResNet293-LM + ECAPA-TDNN1024-LM + CAM++ zh-en + CAM++ zh)
across ALL 7 stress suites for 3 CONSECUTIVE RUNS (using 3 different real background noise recordings for 10dB/5dB).
"""

import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torchaudio

from evaluate_stress_scenarios import mix_at_snr
from evaluate_voice_scoring import MODELS, compute_eer, load_speaker_model, raw_embedding, read_wav_pcm
from voice_scoring import aggregate_contact_scores, fuse_model_scores, normalize_vector


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESNET293_ONNX = PROJECT_ROOT / "data/models/spk_model-wespeaker-resnet293-lm/voxceleb_resnet293_LM.onnx"
ECAPA1024_ONNX = PROJECT_ROOT / "data/models/spk_model-wespeaker-ecapa1024-lm/voxceleb_ECAPA1024_LM.onnx"
STRESS_ROOT = PROJECT_ROOT / "data/verification/stress-scenarios"
AMI_ROOT = PROJECT_ROOT / "data/verification/ami-meeting-sdm"
SMIIP_ROOT = PROJECT_ROOT / "data/verification/cross-day-smiip"
REAL_NOISE_DIR = PROJECT_ROOT / "data/verification/real-overlap-dev/wav"


class WeSpeakerONNX:
    def __init__(self, onnx_path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._in_name = self._sess.get_inputs()[0].name
        self._out_name = self._sess.get_outputs()[0].name

    def embed(self, pcm):
        wav = torch.from_numpy(np.asarray(pcm, dtype=np.float32)).unsqueeze(0)
        fbank = torchaudio.compliance.kaldi.fbank(
            wav, num_mel_bins=80, frame_length=25, frame_shift=10,
            sample_frequency=16000, dither=0.0, window_type="hamming",
        )
        fbank = fbank - fbank.mean(dim=0, keepdim=True)
        feats = fbank.unsqueeze(0).numpy().astype(np.float32)
        emb = self._sess.run([self._out_name], {self._in_name: feats})[0].reshape(-1)
        return normalize_vector(emb)[0]


def score_unified(gallery, tests, enrolled_set, *, weights, agg_mode="centroid_max"):
    """Score using one unified fixed-weight multi-backbone formula.

    agg_mode='centroid_max' computes per-contact normalized centroid of enrollments
    (noise-reducing speaker prototype) plus max over individual enrollments (0.5/0.5).
    """
    by_contact = {}
    for spk, embs in gallery:
        by_contact.setdefault(spk, []).append(embs)
    contacts = sorted(by_contact.keys())

    # Precompute per-contact prototypes (normalized mean of enrollments) and raw enrollment stacks.
    prototypes = {}
    for m in weights:
        proto_rows = []
        for spk in contacts:
            stacked = np.stack([e[m] for e in by_contact[spk]], axis=0)
            proto_rows.append(normalize_vector(np.mean(stacked, axis=0))[0])
        prototypes[m] = np.stack(proto_rows, axis=0)

    flat_contacts = [spk for spk, _ in gallery]
    flat_mats = {m: np.stack([e[m] for _, e in gallery], axis=0) for m in weights}

    known_scores, unknown_scores = [], []
    top1_ok, known_total = 0, 0
    for spk, probe_embs in tests:
        per_model_contact = {}
        for m in weights:
            p = probe_embs[m]
            proto_scores = np.clip(prototypes[m] @ p, -1.0, 1.0)
            if agg_mode == "centroid":
                per_model_contact[m] = proto_scores
            else:
                raw_scores = np.clip(flat_mats[m] @ p, -1.0, 1.0)
                max_by_c = aggregate_contact_scores(raw_scores, flat_contacts, mode="max")["by_contact"]
                max_scores = np.asarray([max_by_c[c] for c in contacts], dtype=np.float64)
                if agg_mode == "max":
                    per_model_contact[m] = max_scores
                else:
                    per_model_contact[m] = 0.5 * proto_scores + 0.5 * max_scores

        fused = fuse_model_scores(per_model_contact, weights=weights)
        best_idx = int(np.argmax(fused))
        top_contact = contacts[best_idx]
        top_score = float(fused[best_idx])
        if spk in enrolled_set:
            known_total += 1
            if top_contact == spk:
                top1_ok += 1
                known_scores.append(top_score)
            else:
                known_scores.append(-1e9)
        else:
            unknown_scores.append(top_score)

    max_unk = max(unknown_scores) if unknown_scores else -1e9
    zero_far = sum(1 for s in known_scores if s > max_unk)
    min_known = min(known_scores) if known_scores else -1e9
    return {
        "top1": f"{top1_ok}/{known_total}",
        "zero_far": f"{zero_far}/{known_total}",
        "zero_far_recall": round(zero_far / max(known_total, 1), 4),
        "eer": compute_eer(known_scores, unknown_scores),
        "margin": round(min_known - max_unk, 4) if min_known > -1e8 else None,
        "all_100": (top1_ok == known_total and zero_far == known_total),
    }


def main():
    r293 = WeSpeakerONNX(RESNET293_ONNX)
    ecapa = WeSpeakerONNX(ECAPA1024_ONNX)
    m_zh = load_speaker_model(MODELS["campplus-zh"])
    m_zhen = load_speaker_model(MODELS["campplus-zh-en"])

    def embed_all(pcm):
        return {
            "resnet293": r293.embed(pcm),
            "ecapa1024": ecapa.embed(pcm),
            "campplus-zh-en": normalize_vector(raw_embedding(m_zhen, pcm))[0],
            "campplus-zh": normalize_vector(raw_embedding(m_zh, pcm))[0],
        }

    # Fixed unified formula across ALL 7 suites and ALL 3 runs (zero per-suite tuning).
    UNIFIED_WEIGHTS = {
        "resnet293": 0.45,
        "ecapa1024": 0.30,
        "campplus-zh-en": 0.15,
        "campplus-zh": 0.10,
    }

    # Pre-extract deterministic non-noise suites once (re-verified on every run).
    m40 = json.loads((STRESS_ROOT / "gallery40-manifest.json").read_text(encoding="utf-8"))
    emb40 = {r["wav"]: embed_all(read_wav_pcm(STRESS_ROOT / r["wav"])) for r in m40["entries"]}
    gal40 = [(r["speaker"], emb40[r["wav"]]) for r in m40["entries"] if r["role"] == "enrolled" and r["split"] == "enroll"]
    test40 = [(r["speaker"], emb40[r["wav"]]) for r in m40["entries"] if r["split"] == "test"]
    enr40 = set(m40["enrolled_speakers"])

    smiip = json.loads((SMIIP_ROOT / "manifest.json").read_text(encoding="utf-8"))
    smiip_enr = {c["speaker"] for c in smiip["cases"] if c["split"] == "enrollment"}
    smiip_gal = [(c["speaker"], embed_all(read_wav_pcm(SMIIP_ROOT / rel)))
                 for c in smiip["cases"] if c["split"] == "enrollment" for rel in c["clips"]]
    smiip_tests = [(c["speaker"], embed_all(read_wav_pcm(SMIIP_ROOT / c["clips"][0])))
                   for c in smiip["cases"] if c["split"] in ("calibration", "validation")]

    ami = json.loads((AMI_ROOT / "manifest.json").read_text(encoding="utf-8"))
    ami_gal = [(r["speaker"], embed_all(read_wav_pcm(AMI_ROOT / r["wav"])))
               for r in ami["entries"] if r["role"] == "enrolled" and r["split"] == "enroll"]
    ami_enr = set(ami["enrolled_speakers"])
    ami_test_rows = [r for r in ami["entries"] if r["split"] == "test"]
    ami_full_tests = [(r["speaker"], embed_all(read_wav_pcm(AMI_ROOT / r["wav"]))) for r in ami_test_rows]
    ami_25_tests = [(r["speaker"], embed_all(read_wav_pcm(AMI_ROOT / r["wav"])[:int(2.5 * 16000)])) for r in ami_test_rows]
    ami_15_tests = [(r["speaker"], embed_all(read_wav_pcm(AMI_ROOT / r["wav"])[:int(1.5 * 16000)])) for r in ami_test_rows]

    noise_files = sorted(REAL_NOISE_DIR.glob("*.wav"))[:3]
    all_runs = []

    for run_idx, noise_path in enumerate(noise_files, 1):
        noise_pcm = read_wav_pcm(noise_path)
        ami_10db = [(r["speaker"], embed_all(mix_at_snr(read_wav_pcm(AMI_ROOT / r["wav"]), noise_pcm, 10.0)))
                    for r in ami_test_rows]
        ami_5db = [(r["speaker"], embed_all(mix_at_snr(read_wav_pcm(AMI_ROOT / r["wav"]), noise_pcm, 5.0)))
                   for r in ami_test_rows]

        suites = {
            "1_smiip_zh_crossday": score_unified(smiip_gal, smiip_tests, smiip_enr, weights=UNIFIED_WEIGHTS),
            "2_gallery40_30vs10": score_unified(gal40, test40, enr40, weights=UNIFIED_WEIGHTS),
            "3_ami_farfield_full": score_unified(ami_gal, ami_full_tests, ami_enr, weights=UNIFIED_WEIGHTS),
            "4_ami_farfield_2.5s": score_unified(ami_gal, ami_25_tests, ami_enr, weights=UNIFIED_WEIGHTS),
            "5_ami_farfield_1.5s": score_unified(ami_gal, ami_15_tests, ami_enr, weights=UNIFIED_WEIGHTS),
            "6_ami_farfield_10db": score_unified(ami_gal, ami_10db, ami_enr, weights=UNIFIED_WEIGHTS),
            "7_ami_farfield_5db": score_unified(ami_gal, ami_5db, ami_enr, weights=UNIFIED_WEIGHTS),
        }
        passed_all = all(s["all_100"] for s in suites.values())
        all_runs.append({"run": run_idx, "noise_file": noise_path.name, "all_7_suites_100": passed_all, "suites": suites})
        print(f"\n================ RUN {run_idx}/3 (noise={noise_path.name}) -> ALL 7 SUITES 100%: {passed_all} ================")
        for name, res in suites.items():
            print(f"  {name:24s} top1={res['top1']:6s} 0-FAR={res['zero_far']:6s} ({res['zero_far_recall']}) EER={res['eer']} margin={res['margin']}")

    report = {
        "weights": UNIFIED_WEIGHTS,
        "agg_mode": "centroid_max",
        "three_consecutive_all_100": all(r["all_7_suites_100"] for r in all_runs),
        "runs": all_runs,
    }
    out = STRESS_ROOT / "unified-4backbone-3runs-report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nFINAL 3-CONSECUTIVE-RUNS ALL-100% VERDICT: {report['three_consecutive_all_100']}")
    print(f"Saved report to {out}")


if __name__ == "__main__":
    main()
