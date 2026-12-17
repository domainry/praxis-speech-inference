"""Build a balanced ZH / EN / JA multilingual cohort (~150 chunks per language) from strictly disjoint speakers."""

import json
import math
from pathlib import Path
import subprocess
import tempfile
import urllib.request

import numpy as np

from evaluate_voice_scoring import MODELS, build_cohort_pcms, load_speaker_model, raw_embedding
from models import DUAL_SPEAKER_IDENTITY, SPEAKER_SNAPSHOTS
from voice_scoring import normalize_matrix, normalize_vector


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COHORT_WAV_ROOT = PROJECT_ROOT / "data/verification/multilingual-public/balanced-cohort-wav"
ZH_SOURCE_DIR = PROJECT_ROOT / "data/verification/real-overlap-dev/wav"
DUAL_OUT = PROJECT_ROOT / "data/verification/multilingual-public/cohort-campplus-dual-multilingual.npz"
ZHEN_OUT = PROJECT_ROOT / "data/verification/multilingual-public/cohort-campplus-zh-en-multilingual.npz"


def fetch_rows(dataset, config, split, offset, length):
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "verdent-recorder-cohort/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read())["rows"]


def download_wav(audio_url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(audio_url, headers={"User-Agent": "verdent-recorder-cohort/1.0"})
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


def collect_disjoint_en_ja(target_per_lang=150):
    # EN: LibriSpeech clean/validation (100% disjoint from test splits used in evaluation!)
    en_dir = COHORT_WAV_ROOT / "en"
    en_dir.mkdir(parents=True, exist_ok=True)
    existing_en = sorted(en_dir.glob("*.wav"))
    if len(existing_en) < target_per_lang:
        count = len(existing_en)
        for offset in range(0, 2400, 80):
            if count >= target_per_lang:
                break
            rows = fetch_rows("openslr/librispeech_asr", "clean", "validation", offset, 40)
            for item in rows:
                if count >= target_per_lang:
                    break
                row = item["row"]
                audio = row.get("audio") or []
                if not audio:
                    continue
                dest = en_dir / f"en-val-{row['id']}.wav"
                if not dest.is_file():
                    download_wav(audio[0]["src"], dest)
                    count += 1

    # JA: ReazonSpeech test offsets 60..300 (100% disjoint from 0..50 used in evaluation!)
    ja_dir = COHORT_WAV_ROOT / "ja"
    ja_dir.mkdir(parents=True, exist_ok=True)
    existing_ja = sorted(ja_dir.glob("*.wav"))
    if len(existing_ja) < target_per_lang:
        count = len(existing_ja)
        for offset in range(60, 420, 60):
            if count >= target_per_lang:
                break
            rows = fetch_rows("japanese-asr/ja_asr.reazonspeech_test", "default", "test", offset, 60)
            for idx, item in enumerate(rows):
                if count >= target_per_lang:
                    break
                row = item["row"]
                audio = row.get("audio") or []
                if not audio:
                    continue
                dest = ja_dir / f"ja-reazon-{offset + idx:04d}.wav"
                if not dest.is_file():
                    download_wav(audio[0]["src"], dest)
                    count += 1

    return en_dir, ja_dir


def main():
    en_dir, ja_dir = collect_disjoint_en_ja(target_per_lang=150)

    zh_chunks = build_cohort_pcms([ZH_SOURCE_DIR], chunk_s=4.0, max_chunks_per_file=2)[:150]
    en_chunks = build_cohort_pcms([en_dir], chunk_s=3.0, max_chunks_per_file=1)[:150]
    ja_chunks = build_cohort_pcms([ja_dir], chunk_s=3.0, max_chunks_per_file=1)[:150]
    print(f"Balanced cohort chunks: zh={len(zh_chunks)}, en={len(en_chunks)}, ja={len(ja_chunks)}")

    chunks = zh_chunks + en_chunks + ja_chunks
    languages = (["zh"] * len(zh_chunks)) + (["en"] * len(en_chunks)) + (["ja"] * len(ja_chunks))

    m_zh = load_speaker_model(MODELS["campplus-zh"])
    m_zhen = load_speaker_model(MODELS["campplus-zh-en"])

    vecs_zhen = []
    vecs_dual = []
    for pcm in chunks:
        u1, _ = normalize_vector(raw_embedding(m_zh, pcm))
        u2, _ = normalize_vector(raw_embedding(m_zhen, pcm))
        vecs_zhen.append(u2)
        vecs_dual.append(np.concatenate([u1, u2]) / math.sqrt(2.0))

    mat_zhen = normalize_matrix(np.stack(vecs_zhen, axis=0)).astype(np.float32)
    mat_dual = normalize_matrix(np.stack(vecs_dual, axis=0)).astype(np.float32)

    zhen_id, zhen_rev = SPEAKER_SNAPSHOTS["campplus-zh-en"].identity
    np.savez(
        str(ZHEN_OUT),
        vectors=mat_zhen,
        languages=np.array(languages),
        model=np.array(zhen_id),
        revision=np.array(zhen_rev),
    )

    dual_id, dual_rev = DUAL_SPEAKER_IDENTITY
    np.savez(
        str(DUAL_OUT),
        vectors=mat_dual,
        languages=np.array(languages),
        model=np.array(dual_id),
        revision=np.array(dual_rev),
    )
    print(f"Saved balanced cohorts: {ZHEN_OUT} ({mat_zhen.shape}) & {DUAL_OUT} ({mat_dual.shape})")


if __name__ == "__main__":
    main()
