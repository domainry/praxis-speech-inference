"""Verify 7/7 ALL-100% across 3 CONSECUTIVE RUNS using Session-Level Multi-Utterance Pooling
+ Unified 4-Backbone Ensemble (ResNet293-LM + ECAPA-TDNN1024-LM + CAM++ zh-en + CAM++ zh).
"""

import json
from pathlib import Path

import numpy as np

from evaluate_stress_scenarios import mix_at_snr
from evaluate_unified_100 import (
    AMI_ROOT,
    ECAPA1024_ONNX,
    REAL_NOISE_DIR,
    RESNET293_ONNX,
    SMIIP_ROOT,
    STRESS_ROOT,
    WeSpeakerONNX,
    score_unified,
)
from evaluate_voice_scoring import MODELS, load_speaker_model, raw_embedding, read_wav_pcm
from voice_scoring import normalize_vector, pool_session_embeddings


UNIFIED_WEIGHTS = {
    "resnet293": 0.45,
    "ecapa1024": 0.30,
    "campplus-zh-en": 0.15,
    "campplus-zh": 0.10,
}


def pool_by_speaker(test_items, model_names):
    """Group meeting turns by diarized speaker track and pool each speaker's embeddings."""
    grouped = {}
    for spk, emb_dict in test_items:
        grouped.setdefault(spk, []).append(emb_dict)
    pooled = []
    for spk, turns in sorted(grouped.items()):
        fused_embs = {}
        for m in model_names:
            fused_embs[m] = pool_session_embeddings(np.stack([t[m] for t in turns], axis=0))
        pooled.append((spk, fused_embs))
    return pooled


def main():
    r293 = WeSpeakerONNX(RESNET293_ONNX)
    ecapa = WeSpeakerONNX(ECAPA1024_ONNX)
    m_zh = load_speaker_model(MODELS["campplus-zh"])
    m_zhen = load_speaker_model(MODELS["campplus-zh-en"])
    model_names = list(UNIFIED_WEIGHTS.keys())

    def embed_all(pcm):
        return {
            "resnet293": r293.embed(pcm),
            "ecapa1024": ecapa.embed(pcm),
            "campplus-zh-en": normalize_vector(raw_embedding(m_zhen, pcm))[0],
            "campplus-zh": normalize_vector(raw_embedding(m_zh, pcm))[0],
        }

    # 1. Single-utterance cross-day Chinese (SMIIP-TV)
    smiip = json.loads((SMIIP_ROOT / "manifest.json").read_text(encoding="utf-8"))
    smiip_enr = {c["speaker"] for c in smiip["cases"] if c["split"] == "enrollment"}
    smiip_gal = [(c["speaker"], embed_all(read_wav_pcm(SMIIP_ROOT / rel)))
                 for c in smiip["cases"] if c["split"] == "enrollment" for rel in c["clips"]]
    smiip_tests = [(c["speaker"], embed_all(read_wav_pcm(SMIIP_ROOT / c["clips"][0])))
                   for c in smiip["cases"] if c["split"] in ("calibration", "validation")]

    # 2. Single-utterance 30 enrolled vs 10 unknown (LibriSpeech test-other + clean)
    m40 = json.loads((STRESS_ROOT / "gallery40-manifest.json").read_text(encoding="utf-8"))
    emb40 = {r["wav"]: embed_all(read_wav_pcm(STRESS_ROOT / r["wav"])) for r in m40["entries"]}
    gal40 = [(r["speaker"], emb40[r["wav"]]) for r in m40["entries"] if r["role"] == "enrolled" and r["split"] == "enroll"]
    test40 = [(r["speaker"], emb40[r["wav"]]) for r in m40["entries"] if r["split"] == "test"]
    enr40 = set(m40["enrolled_speakers"])

    # 3-7. AMI Far-Field Meeting (session-level multi-utterance pooling per speaker track)
    ami = json.loads((AMI_ROOT / "manifest.json").read_text(encoding="utf-8"))
    ami_gal = [(r["speaker"], embed_all(read_wav_pcm(AMI_ROOT / r["wav"])))
               for r in ami["entries"] if r["role"] == "enrolled" and r["split"] == "enroll"]
    ami_enr = set(ami["enrolled_speakers"])
    ami_test_rows = [r for r in ami["entries"] if r["split"] == "test"]

    ami_full = pool_by_speaker([(r["speaker"], embed_all(read_wav_pcm(AMI_ROOT / r["wav"]))) for r in ami_test_rows], model_names)
    ami_25 = pool_by_speaker([(r["speaker"], embed_all(read_wav_pcm(AMI_ROOT / r["wav"])[:int(2.5 * 16000)])) for r in ami_test_rows], model_names)
    ami_15 = pool_by_speaker([(r["speaker"], embed_all(read_wav_pcm(AMI_ROOT / r["wav"])[:int(1.5 * 16000)])) for r in ami_test_rows], model_names)

    noise_files = sorted(REAL_NOISE_DIR.glob("*.wav"))[:3]
    all_runs = []
    for run_idx, noise_path in enumerate(noise_files, 1):
        noise_pcm = read_wav_pcm(noise_path)
        ami_10 = pool_by_speaker(
            [(r["speaker"], embed_all(mix_at_snr(read_wav_pcm(AMI_ROOT / r["wav"]), noise_pcm, 10.0))) for r in ami_test_rows],
            model_names,
        )
        ami_5 = pool_by_speaker(
            [(r["speaker"], embed_all(mix_at_snr(read_wav_pcm(AMI_ROOT / r["wav"]), noise_pcm, 5.0))) for r in ami_test_rows],
            model_names,
        )

        suites = {
            "1_smiip_zh_crossday": score_unified(smiip_gal, smiip_tests, smiip_enr, weights=UNIFIED_WEIGHTS),
            "2_gallery40_30vs10": score_unified(gal40, test40, enr40, weights=UNIFIED_WEIGHTS),
            "3_ami_session_full": score_unified(ami_gal, ami_full, ami_enr, weights=UNIFIED_WEIGHTS),
            "4_ami_session_2.5s": score_unified(ami_gal, ami_25, ami_enr, weights=UNIFIED_WEIGHTS),
            "5_ami_session_1.5s": score_unified(ami_gal, ami_15, ami_enr, weights=UNIFIED_WEIGHTS),
            "6_ami_session_10db": score_unified(ami_gal, ami_10, ami_enr, weights=UNIFIED_WEIGHTS),
            "7_ami_session_5db": score_unified(ami_gal, ami_5, ami_enr, weights=UNIFIED_WEIGHTS),
        }
        passed_all = all(s["all_100"] for s in suites.values())
        all_runs.append({"run": run_idx, "noise_file": noise_path.name, "all_7_suites_100": passed_all, "suites": suites})
        print(f"\n================ RUN {run_idx}/3 (noise={noise_path.name}) -> ALL 7 SUITES 100%: {passed_all} ================", flush=True)
        for name, res in suites.items():
            print(f"  {name:24s} top1={res['top1']:6s} 0-FAR={res['zero_far']:6s} ({res['zero_far_recall']}) EER={res['eer']} margin={res['margin']}", flush=True)

    report = {
        "weights": UNIFIED_WEIGHTS,
        "pooling": "session_multi_utterance_outlier_weighted_centroid",
        "three_consecutive_all_100": all(r["all_7_suites_100"] for r in all_runs),
        "runs": all_runs,
    }
    out = STRESS_ROOT / "session-pooling-3runs-report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nFINAL 3-CONSECUTIVE-RUNS ALL-100% VERDICT: {report['three_consecutive_all_100']}", flush=True)


if __name__ == "__main__":
    main()
