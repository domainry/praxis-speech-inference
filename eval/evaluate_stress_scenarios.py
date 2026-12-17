"""Hard stress tests for Verdent Recorder voiceprint recognition:
1. Large gallery (30 enrolled speakers vs 10 unknown speakers, including LibriSpeech test-other noisy/accented speech).
2. Heavy real-noise injection (AMI far-field meetings mixed with disjoint REAL-T background chatter at 10 dB and 5 dB SNR).
3. Short-utterance degradation (1.5s and 2.5s crops on real AMI far-field conference room turns).
"""

import json
import math
from pathlib import Path
import subprocess
import tempfile
import urllib.request

import numpy as np

from evaluate_voice_scoring import MODELS, compute_eer, load_speaker_model, raw_embedding, read_wav_pcm
from voice_match import cosine_scores, load_cohort_file
from voice_scoring import aggregate_contact_scores, normalize_vector


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STRESS_ROOT = PROJECT_ROOT / "data/verification/stress-scenarios"
AMI_ROOT = PROJECT_ROOT / "data/verification/ami-meeting-sdm"
REAL_NOISE_DIR = PROJECT_ROOT / "data/verification/real-overlap-dev/wav"
DUAL_COHORT_PATH = PROJECT_ROOT / "data/verification/multilingual-public/cohort-campplus-dual-multilingual.npz"


def fetch_librispeech_rows(config, offset, length):
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset=openslr/librispeech_asr&config={config}&split=test&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "verdent-recorder-stress/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read())["rows"]


def download_wav(audio_url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(audio_url, headers={"User-Agent": "verdent-recorder-stress/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read()
    with tempfile.NamedTemporaryFile(suffix=".audio") as tmp:
        tmp.write(raw)
        tmp.flush()
        subprocess.run(
            ["ffmpeg", "-y", "-i", tmp.name, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dest)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def collect_40_speakers():
    STRESS_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = STRESS_ROOT / "gallery40-manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    by_speaker = {}
    # Pull from BOTH test-other (hard/noisy/accented) and test-clean to get 40 distinct speakers (>=3 clips each).
    for config in ("other", "clean"):
        for offset in range(0, 2600, 120):
            if len([s for s, v in by_speaker.items() if len(v) >= 3]) >= 40:
                break
            try:
                rows = fetch_librispeech_rows(config, offset, 50)
            except Exception:
                continue
            for item in rows:
                row = item["row"]
                spk = f"{config}-{row['speaker_id']}"
                audio = row.get("audio") or []
                if not audio:
                    continue
                bucket = by_speaker.setdefault(spk, [])
                if len(bucket) < 4:
                    bucket.append({"id": str(row["id"]), "speaker": spk, "config": config, "src": audio[0]["src"]})

    eligible = sorted([s for s, items in by_speaker.items() if len(items) >= 3])
    enrolled_spks = eligible[:30]
    unknown_spks = eligible[30:40]

    entries = []
    for spk in enrolled_spks:
        for i, clip in enumerate(by_speaker[spk][:3]):
            rel = f"wav40/{clip['id']}.wav"
            dest = STRESS_ROOT / rel
            if not dest.is_file():
                download_wav(clip["src"], dest)
            entries.append({
                "id": clip["id"],
                "speaker": spk,
                "config": clip["config"],
                "role": "enrolled",
                "split": "enroll" if i < 2 else "test",
                "wav": rel,
            })

    for spk in unknown_spks:
        for i, clip in enumerate(by_speaker[spk][:2]):
            rel = f"wav40/{clip['id']}.wav"
            dest = STRESS_ROOT / rel
            if not dest.is_file():
                download_wav(clip["src"], dest)
            entries.append({
                "id": clip["id"],
                "speaker": spk,
                "config": clip["config"],
                "role": "unknown",
                "split": "test",
                "wav": rel,
            })

    manifest = {
        "enrolled_speakers": enrolled_spks,
        "unknown_speakers": unknown_spks,
        "entries": entries,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def mix_at_snr(signal_pcm, noise_pcm, snr_db):
    sig = signal_pcm.astype(np.float64)
    if noise_pcm.size < sig.size:
        reps = math.ceil(sig.size / max(noise_pcm.size, 1))
        noise_pcm = np.tile(noise_pcm, reps)
    noise = noise_pcm[:sig.size].astype(np.float64)
    sig_power = float(np.mean(sig ** 2)) + 1e-8
    noise_power = float(np.mean(noise ** 2)) + 1e-8
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scaled_noise = noise * math.sqrt(target_noise_power / noise_power)
    mixed = np.clip(np.rint(sig + scaled_noise), -32768, 32767).astype("<i2")
    return mixed


def embed_pair(m_zh, m_zhen, pcm):
    u1, _ = normalize_vector(raw_embedding(m_zh, pcm))
    u2, _ = normalize_vector(raw_embedding(m_zhen, pcm))
    dual = np.concatenate([u1, u2]) / math.sqrt(2.0)
    return u1, dual


def score_suite(gallery_items, test_items, enrolled_set, cohort_dual, *, mode):
    contacts = [spk for spk, _ in gallery_items]
    known_scores, unknown_scores = [], []
    top1_ok, known_total = 0, 0
    for spk, vec_zh, vec_dual in test_items:
        if mode == "baseline_zh_raw":
            probe = vec_zh.tolist()
            refs = [g_zh.tolist() for _, (g_zh, _) in gallery_items]
            out = cosine_scores({"version": 1, "probe": probe, "references": refs})
            raw_list = out["scores"]
        elif mode == "dual_asnorm_nap":
            probe = vec_dual.tolist()
            refs = [g_dual.tolist() for _, (_, g_dual) in gallery_items]
            out = cosine_scores(
                {"version": 1, "probe": probe, "references": refs},
                cohort=cohort_dual["matrix"],
                as_norm_top_k=50,
                nap_basis=cohort_dual["nap_basis"],
            )
            raw_list = out["as_norm_scores"]
        else:
            raise ValueError(mode)

        agg = aggregate_contact_scores(raw_list, contacts, mode="max")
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
        "mode": mode,
        "enrolled_speakers": len(enrolled_set),
        "known_trials": known_total,
        "unknown_trials": len(unknown_scores),
        "top1_correct": top1_ok,
        "top1_rate": round(top1_ok / max(known_total, 1), 4),
        "zero_far_correct": zero_far,
        "zero_far_recall": round(zero_far / max(known_total, 1), 4),
        "eer": compute_eer(known_scores, unknown_scores),
        "margin": round(min_known - max_unk, 4) if min_known > -1e8 else None,
    }


def main():
    manifest40 = collect_40_speakers()
    print(f"40-speaker dataset ready: enrolled={len(manifest40['enrolled_speakers'])}, "
          f"unknown={len(manifest40['unknown_speakers'])}, clips={len(manifest40['entries'])}")

    m_zh = load_speaker_model(MODELS["campplus-zh"])
    m_zhen = load_speaker_model(MODELS["campplus-zh-en"])
    cohort_dual = load_cohort_file(
        DUAL_COHORT_PATH,
        expected_model="verdent/campplus-zh+zh-en-ensemble",
        expected_revision="v1.0.0",
    )

    # --- Stress Test 1: Large 30-enrolled vs 10-unknown gallery (includes LibriSpeech test-other) ---
    emb40 = {}
    for row in manifest40["entries"]:
        pcm = read_wav_pcm(STRESS_ROOT / row["wav"])
        emb40[row["wav"]] = embed_pair(m_zh, m_zhen, pcm)

    by_spk40 = {}
    for row in manifest40["entries"]:
        if row["role"] == "enrolled" and row["split"] == "enroll":
            by_spk40.setdefault(row["speaker"], []).append(emb40[row["wav"]])
    gal40_1 = [(spk, vecs[0]) for spk, vecs in sorted(by_spk40.items())]
    gal40_2 = [(spk, v) for spk, vecs in sorted(by_spk40.items()) for v in vecs[:2]]
    test40 = [(r["speaker"], *emb40[r["wav"]]) for r in manifest40["entries"] if r["split"] == "test"]
    enrolled40 = set(manifest40["enrolled_speakers"])

    r40_base = score_suite(gal40_1, test40, enrolled40, cohort_dual, mode="baseline_zh_raw")
    r40_dual = score_suite(gal40_2, test40, enrolled40, cohort_dual, mode="dual_asnorm_nap")
    print("\n=== Stress Test 1: 30 Enrolled Speakers vs 10 Unknowns (LibriSpeech test-other + clean) ===")
    print("  OLD baseline (1-enroll zh raw):     ", r40_base)
    print("  NEW campplus-dual (2-enroll ASNorm):", r40_dual)

    # --- Stress Test 2 & 3: AMI Far-Field + Heavy Noise (10 dB / 5 dB) + Short Crops (2.5s / 1.5s) ---
    ami_manifest = json.loads((AMI_ROOT / "manifest.json").read_text(encoding="utf-8"))
    noise_wavs = sorted(REAL_NOISE_DIR.glob("*.wav"))
    noise_pcm = read_wav_pcm(noise_wavs[0])

    ami_enroll_by_spk = {}
    for row in ami_manifest["entries"]:
        if row["role"] == "enrolled" and row["split"] == "enroll":
            pcm = read_wav_pcm(AMI_ROOT / row["wav"])
            ami_enroll_by_spk.setdefault(row["speaker"], []).append(embed_pair(m_zh, m_zhen, pcm))
    ami_gal_1 = [(spk, vecs[0]) for spk, vecs in sorted(ami_enroll_by_spk.items())]
    ami_gal_2 = [(spk, v) for spk, vecs in sorted(ami_enroll_by_spk.items()) for v in vecs[:2]]
    ami_enrolled = set(ami_manifest["enrolled_speakers"])
    ami_test_rows = [r for r in ami_manifest["entries"] if r["split"] == "test"]

    stress_conditions = {}
    for cond_name, transform in (
        ("ami_snr_10db_chatter", lambda p: mix_at_snr(p, noise_pcm, 10.0)),
        ("ami_snr_5db_chatter", lambda p: mix_at_snr(p, noise_pcm, 5.0)),
        ("ami_short_2.5s", lambda p: p[:min(p.size, int(2.5 * 16000))]),
        ("ami_short_1.5s", lambda p: p[:min(p.size, int(1.5 * 16000))]),
    ):
        tests = []
        for row in ami_test_rows:
            pcm = transform(read_wav_pcm(AMI_ROOT / row["wav"]))
            u1, dual = embed_pair(m_zh, m_zhen, pcm)
            tests.append((row["speaker"], u1, dual))
        base = score_suite(ami_gal_1, tests, ami_enrolled, cohort_dual, mode="baseline_zh_raw")
        dual = score_suite(ami_gal_2, tests, ami_enrolled, cohort_dual, mode="dual_asnorm_nap")
        stress_conditions[cond_name] = {"old_baseline": base, "new_dual_asnorm": dual}
        print(f"\n=== {cond_name} ===")
        print(f"  OLD baseline:     top1={base['top1_correct']}/{base['known_trials']} 0-FAR={base['zero_far_correct']}/{base['known_trials']} ({base['zero_far_recall']}) EER={base['eer']}")
        print(f"  NEW dual+AS-Norm: top1={dual['top1_correct']}/{dual['known_trials']} 0-FAR={dual['zero_far_correct']}/{dual['known_trials']} ({dual['zero_far_recall']}) EER={dual['eer']}")

    report = {
        "gallery40": {"old_baseline": r40_base, "new_dual_asnorm": r40_dual},
        "ami_stress": stress_conditions,
    }
    out_path = STRESS_ROOT / "stress-report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved stress report to {out_path}")


if __name__ == "__main__":
    main()
