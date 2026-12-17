"""Download and benchmark real far-field conference room meeting recordings (AMI SDM test split)."""

import json
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request

import numpy as np

from evaluate_voice_scoring import MODELS, compute_eer, load_speaker_model, raw_embedding, read_wav_pcm
from multilingual import clean_asr_text, mixed_error_rate
from voice_match import load_cohort_file
from voice_scoring import aggregate_contact_scores, cross_lingual_as_norm_scores, fuse_model_scores, normalize_vector


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT_ROOT / "data/verification/ami-meeting-sdm"
SENSEVOICE_DIR = PROJECT_ROOT / "data/models/asr-sensevoice-small-master"
VAD_DIR = PROJECT_ROOT / "data/models/vad_model-v2.0.4"
MULTILINGUAL_COHORT = PROJECT_ROOT / "data/verification/multilingual-public/cohort-campplus-zh-en-multilingual.npz"
ZH_COHORT = PROJECT_ROOT / "data/verification/cross-day-smiip/cohort-campplus-zh.npz"


def fetch_rows(offset, length):
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset=edinburghcstr/ami&config=sdm&split=test&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "verdent-recorder-eval/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read())["rows"]


def download_wav(audio_url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(audio_url, headers={"User-Agent": "verdent-recorder-eval/1.0"})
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


def collect_ami_sdm():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_ROOT / "manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    by_speaker = {}
    # Scan across multiple meetings in AMI SDM test split (total ~12k rows).
    for offset in (0, 800, 2500, 4500, 6500, 8500, 10500):
        rows = fetch_rows(offset, 60)
        for item in rows:
            row = item["row"]
            dur = float(row.get("end_time", 0)) - float(row.get("begin_time", 0))
            if dur < 2.5 or dur > 12.0:
                continue
            text = (row.get("text") or "").strip()
            audio = row.get("audio") or []
            spk = str(row.get("speaker_id") or "").strip()
            mtg = str(row.get("meeting_id") or "").strip()
            if not spk or not mtg or not audio or len(text.split()) < 4:
                continue
            by_speaker.setdefault(spk, []).append({
                "id": str(row.get("audio_id") or f"{mtg}-{spk}-{int(row['begin_time']*100)}"),
                "meeting_id": mtg,
                "speaker": spk,
                "duration_s": round(dur, 2),
                "text": text,
                "src": audio[0]["src"],
            })

    # Pick speakers with >= 5 turns for enrolled (up to 6 speakers), and distinct speakers for unknown (up to 6 speakers).
    eligible = sorted([s for s, items in by_speaker.items() if len(items) >= 5])
    others = sorted([s for s, items in by_speaker.items() if 2 <= len(items) < 5 or s not in eligible[:6]])
    enrolled_spks = eligible[:6]
    unknown_spks = [s for s in others if s not in enrolled_spks][:6]

    entries = []
    for spk in enrolled_spks:
        for i, item in enumerate(by_speaker[spk][:5]):
            rel = f"wav/{spk}_{i:02d}.wav"
            dest = OUT_ROOT / rel
            if not dest.is_file():
                download_wav(item["src"], dest)
            entries.append({
                "id": item["id"],
                "meeting_id": item["meeting_id"],
                "speaker": spk,
                "role": "enrolled",
                "split": "enroll" if i < 2 else "test",
                "duration_s": item["duration_s"],
                "text": item["text"],
                "wav": rel,
            })

    for spk in unknown_spks:
        for i, item in enumerate(by_speaker[spk][:3]):
            rel = f"wav/{spk}_{i:02d}.wav"
            dest = OUT_ROOT / rel
            if not dest.is_file():
                download_wav(item["src"], dest)
            entries.append({
                "id": item["id"],
                "meeting_id": item["meeting_id"],
                "speaker": spk,
                "role": "unknown",
                "split": "test",
                "duration_s": item["duration_s"],
                "text": item["text"],
                "wav": rel,
            })

    manifest = {
        "dataset": "edinburghcstr/ami (sdm, test — real far-field conference room table microphone)",
        "enrolled_speakers": enrolled_spks,
        "unknown_speakers": unknown_spks,
        "entries": entries,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_benchmark():
    manifest = collect_ami_sdm()
    entries = manifest["entries"]
    print(f"AMI SDM far-field meeting clips: total={len(entries)}, "
          f"enrolled_speakers={len(manifest['enrolled_speakers'])}, unknown_speakers={len(manifest['unknown_speakers'])}")

    # 1. ASR on 20 far-field conference room turns
    from funasr import AutoModel

    sv = AutoModel(
        model=str(SENSEVOICE_DIR),
        vad_model=str(VAD_DIR),
        device="cpu",
        ncpu=4,
        trust_remote_code=False,
        disable_update=True,
        disable_pbar=True,
        disable_log=True,
        log_level="ERROR",
    )
    asr_rows = [e for e in entries if e["split"] == "test"][:20]
    edits, ref_tokens, lang_ok = 0, 0, 0
    asr_samples = []
    for row in asr_rows:
        raw = sv.generate(input=str(OUT_ROOT / row["wav"]), language="auto", use_itn=True, merge_vad=True, output_timestamp=True)
        text, detected = clean_asr_text(raw[0].get("text", "") if raw else "")
        score = mixed_error_rate(row["text"], text)
        edits += score["edits"]
        ref_tokens += score["reference_tokens"]
        if detected == "en":
            lang_ok += 1
        asr_samples.append({"id": row["id"], "meeting": row["meeting_id"], "detected": detected,
                            "ref": row["text"], "hyp": text, "mer": score["mer"]})
    asr_summary = {
        "clips": len(asr_rows),
        "lang_acc": round(lang_ok / max(len(asr_rows), 1), 4),
        "micro_mer": round(edits / max(ref_tokens, 1), 4),
        "edits": edits,
        "ref_tokens": ref_tokens,
    }
    print(f"[AMI SDM Far-Field ASR] clips={asr_summary['clips']} lang_acc={asr_summary['lang_acc']} "
          f"WER/MER={asr_summary['micro_mer']} ({edits}/{ref_tokens})")

    # 2. Far-field meeting Speaker Verification
    models = {name: load_speaker_model(path) for name, path in MODELS.items() if path.is_dir()}
    cohort_zh = load_cohort_file(ZH_COHORT)
    cohort_zhen = load_cohort_file(MULTILINGUAL_COHORT)

    emb_cache = {}
    for row in entries:
        pcm = read_wav_pcm(OUT_ROOT / row["wav"])
        emb_cache[row["wav"]] = {m: normalize_vector(raw_embedding(model, pcm))[0] for m, model in models.items()}

    # Build 1-enroll and 2-enroll galleries.
    by_spk = {}
    for r in entries:
        if r["role"] == "enrolled" and r["split"] == "enroll":
            by_spk.setdefault(r["speaker"], []).append(r["wav"])
    single_gal = [(spk, wavs[0]) for spk, wavs in sorted(by_spk.items())]
    multi_gal = [(spk, w) for spk, wavs in sorted(by_spk.items()) for w in wavs[:2]]
    test_rows = [r for r in entries if r["split"] == "test"]
    enrolled_set = set(manifest["enrolled_speakers"])

    configs = [
        ("1_campplus_zh_raw_1enroll", ["campplus-zh"], False, False),
        ("2_campplus_zhen_raw_1enroll", ["campplus-zh-en"], False, False),
        ("3_eres2netv2_raw_1enroll", ["eres2net-v2"], False, False),
        ("4_campplus_zh_asnorm_1enroll", ["campplus-zh"], True, False),
        ("5_campplus_zhen_multilingual_asnorm_1enroll", ["campplus-zh-en"], True, False),
        ("6_campplus_zhen_multilingual_asnorm_2enroll", ["campplus-zh-en"], True, True),
        ("7_ensemble2_asnorm_2enroll", ["campplus-zh", "campplus-zh-en"], True, True),
        ("8_ensemble3_raw_2enroll", ["campplus-zh", "campplus-zh-en", "eres2net-v2"], False, True),
    ]

    sv_results = []
    for name, model_names, use_asnorm, use_multi in configs:
        gal = multi_gal if use_multi else single_gal
        contacts = [spk for spk, _ in gal]
        known_scores, unknown_scores = [], []
        top1_ok, known_total = 0, 0
        for row in test_rows:
            per_model = {}
            for m in model_names:
                probe_vec = emb_cache[row["wav"]][m]
                gal_mat = np.stack([emb_cache[w][m] for _, w in gal], axis=0)
                if use_asnorm and m == "campplus-zh":
                    res = cross_lingual_as_norm_scores(probe_vec, gal_mat, cohort_zh["matrix"], top_k=50)
                    per_model[m] = res["scores"]
                elif use_asnorm and m == "campplus-zh-en":
                    res = cross_lingual_as_norm_scores(
                        probe_vec, gal_mat, cohort_zhen["matrix"], nap_basis=cohort_zhen["nap_basis"], top_k=50
                    )
                    per_model[m] = res["scores"]
                else:
                    per_model[m] = np.clip(gal_mat @ probe_vec, -1.0, 1.0)
            fused = fuse_model_scores(per_model)
            agg = aggregate_contact_scores(fused, contacts, mode="max")
            if row["speaker"] in enrolled_set:
                known_total += 1
                if agg["top_contact"] == row["speaker"]:
                    top1_ok += 1
                    known_scores.append(agg["top_score"])
                else:
                    known_scores.append(-1e9)
            else:
                unknown_scores.append(agg["top_score"])

        max_unk = max(unknown_scores) if unknown_scores else -1e9
        min_known = min(known_scores) if known_scores else -1e9
        zero_far = sum(1 for s in known_scores if s > max_unk)
        row_out = {
            "method": name,
            "known_total": known_total,
            "unknown_total": len(unknown_scores),
            "top1_correct": top1_ok,
            "top1_rate": round(top1_ok / max(known_total, 1), 4),
            "zero_far_correct": zero_far,
            "zero_far_recall": round(zero_far / max(known_total, 1), 4),
            "eer": compute_eer(known_scores, unknown_scores),
            "separation_margin": round(min_known - max_unk, 4) if (known_scores and unknown_scores) else None,
        }
        sv_results.append(row_out)
        print(f"  {name:44s} top1={top1_ok}/{known_total} ({row_out['top1_rate']}) "
              f"0-FAR={zero_far}/{known_total} ({row_out['zero_far_recall']}) "
              f"EER={row_out['eer']} margin={row_out['separation_margin']}")

    report = {"dataset": manifest["dataset"], "asr_summary": asr_summary, "sv_results": sv_results, "asr_samples": asr_samples[:8]}
    report_path = OUT_ROOT / "ami-sdm-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    run_benchmark()
