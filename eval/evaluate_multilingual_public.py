"""End-to-end multilingual (ZH / EN / JA) real-audio benchmark for SenseVoiceSmall ASR and 3-backbone NAP+AS-Norm SV."""

import json
from pathlib import Path
import time

import numpy as np

from evaluate_voice_scoring import (
    MODELS,
    build_cohort_pcms,
    compute_eer,
    load_speaker_model,
    raw_embedding,
    read_wav_pcm,
)
from multilingual import clean_asr_text, mixed_error_rate
from voice_scoring import (
    aggregate_contact_scores,
    cross_lingual_as_norm_scores,
    fit_language_nap,
    fuse_model_scores,
    normalize_vector,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data/verification/multilingual-public"
MANIFEST_PATH = DATA_ROOT / "manifest.json"
ZH_COHORT_DIR = PROJECT_ROOT / "data/verification/real-overlap-dev/wav"
SENSEVOICE_DIR = PROJECT_ROOT / "data/models/asr-sensevoice-small-master"
VAD_DIR = PROJECT_ROOT / "data/models/vad_model-v2.0.4"
REPORT_PATH = DATA_ROOT / "multilingual-benchmark-report.json"


def run_asr_eval(manifest):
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
    by_lang = {}
    details = []
    for row in manifest["asr_eval"]:
        wav_path = DATA_ROOT / row["wav"]
        started = time.monotonic()
        raw = sv.generate(input=str(wav_path), language="auto", use_itn=True, merge_vad=True, output_timestamp=True)
        elapsed_ms = round((time.monotonic() - started) * 1000)
        text, detected = clean_asr_text(raw[0].get("text", "") if raw else "")
        score = mixed_error_rate(row["text"], text)
        lang = row["language"]
        bucket = by_lang.setdefault(lang, {"total": 0, "lang_correct": 0, "edits": 0, "ref_tokens": 0, "ms": []})
        bucket["total"] += 1
        if detected == lang:
            bucket["lang_correct"] += 1
        bucket["edits"] += score["edits"]
        bucket["ref_tokens"] += score["reference_tokens"]
        bucket["ms"].append(elapsed_ms)
        details.append({
            "id": row["id"],
            "expected_language": lang,
            "detected_language": detected,
            "reference": row["text"],
            "hypothesis": text,
            "mer": score["mer"],
            "elapsed_ms": elapsed_ms,
        })

    summary = {}
    for lang, bucket in sorted(by_lang.items()):
        summary[lang] = {
            "clips": bucket["total"],
            "language_detection_accuracy": round(bucket["lang_correct"] / bucket["total"], 4),
            "micro_mer": round(bucket["edits"] / max(bucket["ref_tokens"], 1), 4),
            "edits": bucket["edits"],
            "reference_tokens": bucket["ref_tokens"],
            "median_ms": int(np.median(bucket["ms"])),
        }
    return summary, details


def build_multilingual_cohort_pcms():
    # Balance cohort across ZH, EN, and JA using strictly disjoint speakers.
    zh_chunks = build_cohort_pcms([ZH_COHORT_DIR], chunk_s=4.0, max_chunks_per_file=4)
    en_chunks = build_cohort_pcms([DATA_ROOT / "cohort/en"], chunk_s=3.0, max_chunks_per_file=2)
    ja_chunks = build_cohort_pcms([DATA_ROOT / "cohort/ja"], chunk_s=3.0, max_chunks_per_file=2)
    pcms = zh_chunks + en_chunks + ja_chunks
    langs = (["zh"] * len(zh_chunks)) + (["en"] * len(en_chunks)) + (["ja"] * len(ja_chunks))
    return pcms, langs, {"zh": len(zh_chunks), "en": len(en_chunks), "ja": len(ja_chunks)}


def evaluate_sv_suite(suite_name, rows, emb_cache, cohorts, nap_bases):
    enrolled_rows = [r for r in rows if r["role"] == "enrolled" and r["split"] == "enroll"]
    test_rows = [r for r in rows if r["split"] == "test"]
    enrolled_speakers = sorted({r["speaker"] for r in enrolled_rows})

    # Build 1-clip and 2-clip enrollment galleries.
    by_spk = {}
    for r in enrolled_rows:
        by_spk.setdefault(r["speaker"], []).append(r["wav"])
    single_gallery = [(spk, wavs[0]) for spk, wavs in sorted(by_spk.items())]
    multi_gallery = [(spk, wav) for spk, wavs in sorted(by_spk.items()) for wav in wavs[:2]]

    configs = [
        ("1_campplus_zh_raw_1enroll", ["campplus-zh"], False, False, False),
        ("2_campplus_zhen_raw_1enroll", ["campplus-zh-en"], False, False, False),
        ("3_eres2netv2_raw_1enroll", ["eres2net-v2"], False, False, False),
        ("4_campplus_zhen_asnorm_nap_1enroll", ["campplus-zh-en"], True, True, False),
        ("5_ensemble3_raw_1enroll", ["campplus-zh", "campplus-zh-en", "eres2net-v2"], False, False, False),
        ("6_ensemble3_asnorm_nap_1enroll", ["campplus-zh", "campplus-zh-en", "eres2net-v2"], True, True, False),
        ("7_ensemble3_asnorm_nap_2enroll", ["campplus-zh", "campplus-zh-en", "eres2net-v2"], True, True, True),
    ]

    results = []
    for name, model_names, use_asnorm, use_nap, use_multi in configs:
        gallery_items = multi_gallery if use_multi else single_gallery
        contacts = [spk for spk, _ in gallery_items]
        known_scores, unknown_scores = [], []
        top1_ok, known_total = 0, 0
        for row in test_rows:
            per_model = {}
            for m in model_names:
                probe_vec = emb_cache[row["wav"]][m]
                gal_mat = np.stack([emb_cache[w][m] for _, w in gallery_items], axis=0)
                if use_asnorm:
                    res = cross_lingual_as_norm_scores(
                        probe_vec,
                        gal_mat,
                        cohorts[m],
                        nap_basis=nap_bases[m] if use_nap else None,
                        top_k=min(50, cohorts[m].shape[0]),
                    )
                    per_model[m] = res["scores"]
                else:
                    per_model[m] = np.clip(gal_mat @ probe_vec, -1.0, 1.0)
            fused = fuse_model_scores(per_model)
            agg = aggregate_contact_scores(fused, contacts, mode="max")
            if row["speaker"] in enrolled_speakers:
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
        results.append({
            "suite": suite_name,
            "method": name,
            "known_total": known_total,
            "unknown_total": len(unknown_scores),
            "top1_correct": top1_ok,
            "top1_rate": round(top1_ok / max(known_total, 1), 4),
            "zero_far_correct": zero_far,
            "zero_far_recall": round(zero_far / max(known_total, 1), 4),
            "eer": compute_eer(known_scores, unknown_scores),
            "separation_margin": round(min_known - max_unk, 4) if (known_scores and unknown_scores) else None,
        })
    return results


def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    print("=== Running SenseVoiceSmall Real Audio ASR Eval (ZH / EN / JA) ===")
    asr_summary, asr_details = run_asr_eval(manifest)
    for lang, stats in asr_summary.items():
        print(f"  [{lang.upper()}] clips={stats['clips']} lang_acc={stats['language_detection_accuracy']} "
              f"MER={stats['micro_mer']} ({stats['edits']}/{stats['reference_tokens']}) median={stats['median_ms']}ms")

    print("\n=== Running 3-Backbone + Multilingual (ZH+EN+JA) NAP + AS-Norm SV Eval ===")
    cohort_pcms, cohort_langs, cohort_counts = build_multilingual_cohort_pcms()
    print(f"Multilingual cohort chunks: {cohort_counts} (total={len(cohort_pcms)})")

    models = {name: load_speaker_model(path) for name, path in MODELS.items() if path.is_dir()}
    cohorts, nap_bases = {}, {}
    for m_name, model in models.items():
        vecs = np.stack([normalize_vector(raw_embedding(model, pcm))[0] for pcm in cohort_pcms], axis=0)
        cohorts[m_name] = vecs
        nap_bases[m_name] = fit_language_nap(vecs, cohort_langs)

    all_sv_wavs = sorted({r["wav"] for r in manifest["sv_en"] + manifest["sv_ja"]})
    emb_cache = {}
    for rel in all_sv_wavs:
        pcm = read_wav_pcm(DATA_ROOT / rel)
        emb_cache[rel] = {m_name: normalize_vector(raw_embedding(model, pcm))[0] for m_name, model in models.items()}

    sv_en_results = evaluate_sv_suite("en_librispeech_multispeaker", manifest["sv_en"], emb_cache, cohorts, nap_bases)
    sv_ja_results = evaluate_sv_suite("ja_jsut_vs_reazonspeech", manifest["sv_ja"], emb_cache, cohorts, nap_bases)

    for title, rows in (("English Multi-Speaker (LibriSpeech)", sv_en_results), ("Japanese (JSUT vs ReazonSpeech)", sv_ja_results)):
        print(f"\n--- {title} ---")
        for row in rows:
            print(f"  {row['method']:35s} top1={row['top1_correct']}/{row['known_total']} "
                  f"0-FAR={row['zero_far_correct']}/{row['known_total']} ({row['zero_far_recall']}) "
                  f"EER={row['eer']} margin={row['separation_margin']}")

    report = {
        "asr_summary": asr_summary,
        "cohort_counts": cohort_counts,
        "sv_en": sv_en_results,
        "sv_ja": sv_ja_results,
        "asr_samples": asr_details[:15],
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
