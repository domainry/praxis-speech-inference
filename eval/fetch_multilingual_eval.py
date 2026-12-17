"""Fetch a small, reproducible set of real public ZH/EN/JA human speech clips via HuggingFace Datasets Server."""

import json
from pathlib import Path
import subprocess
import tempfile
import urllib.request


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT_ROOT / "data/verification/multilingual-public"


def fetch_rows(dataset, config, split, offset, length):
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "verdent-recorder-eval/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read())["rows"]


def download_as_pcm16_wav(audio_url, dest_wav):
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(audio_url, headers={"User-Agent": "verdent-recorder-eval/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read()
    with tempfile.NamedTemporaryFile(suffix=".audio") as tmp:
        tmp.write(raw)
        tmp.flush()
        subprocess.run(
            ["ffmpeg", "-y", "-i", tmp.name, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dest_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {"sources": {}, "asr_eval": [], "sv_en": [], "sv_ja": [], "cohort": {"en": [], "ja": []}}

    # 1. English multi-speaker from LibriSpeech clean/test (collect speakers across offsets)
    en_by_speaker = {}
    for offset in (0, 80, 160, 240, 320, 400, 480, 560, 640, 720):
        rows = fetch_rows("openslr/librispeech_asr", "clean", "test", offset, 25)
        for item in rows:
            row = item["row"]
            spk = str(row["speaker_id"])
            audio_list = row.get("audio") or []
            if not audio_list or not row.get("text"):
                continue
            en_by_speaker.setdefault(spk, []).append({
                "id": str(row["id"]),
                "speaker": f"en-{spk}",
                "text": row["text"].strip(),
                "src": audio_list[0]["src"],
            })

    selected_en_speakers = [spk for spk, items in sorted(en_by_speaker.items()) if len(items) >= 3]
    print(f"Found {len(selected_en_speakers)} LibriSpeech speakers with >=3 clips")

    # Use first 6 speakers for EN SV enrolled+test, next 4 for EN SV unknowns, remaining for EN cohort.
    for idx, spk in enumerate(selected_en_speakers[:10]):
        role = "enrolled" if idx < 6 else "unknown"
        clips = en_by_speaker[spk][:4] if role == "enrolled" else en_by_speaker[spk][:3]
        for j, clip in enumerate(clips):
            rel = f"en/{clip['id']}.wav"
            dest = OUT_ROOT / rel
            if not dest.is_file():
                download_as_pcm16_wav(clip["src"], dest)
            entry = {"id": clip["id"], "language": "en", "speaker": clip["speaker"], "role": role,
                     "split": "enroll" if (role == "enrolled" and j < 2) else "test",
                     "text": clip["text"], "wav": rel}
            manifest["sv_en"].append(entry)
            if len([r for r in manifest["asr_eval"] if r["language"] == "en"]) < 20:
                manifest["asr_eval"].append(entry)

    # EN cohort from disjoint speakers (never in sv_en!).
    for spk in selected_en_speakers[10:]:
        for clip in en_by_speaker[spk][:3]:
            rel = f"cohort/en/{clip['id']}.wav"
            dest = OUT_ROOT / rel
            if not dest.is_file():
                download_as_pcm16_wav(clip["src"], dest)
            manifest["cohort"]["en"].append(rel)

    # 2. Japanese: JSUT (same studio speaker) + ReazonSpeech (diverse broadcast speakers)
    jsut_rows = fetch_rows("japanese-asr/ja_asr.jsut_basic5000", "default", "test", 0, 12)
    for idx, item in enumerate(jsut_rows):
        row = item["row"]
        audio_list = row.get("audio") or []
        if not audio_list or not row.get("transcription"):
            continue
        cid = f"jsut-{idx:03d}"
        rel = f"ja/{cid}.wav"
        dest = OUT_ROOT / rel
        if not dest.is_file():
            download_as_pcm16_wav(audio_list[0]["src"], dest)
        entry = {"id": cid, "language": "ja", "speaker": "ja-jsut", "role": "enrolled",
                 "split": "enroll" if idx < 2 else "test",
                 "text": row["transcription"].strip(), "wav": rel}
        manifest["sv_ja"].append(entry)

    reazon_rows = fetch_rows("japanese-asr/ja_asr.reazonspeech_test", "default", "test", 0, 50)
    for idx, item in enumerate(reazon_rows):
        row = item["row"]
        audio_list = row.get("audio") or []
        if not audio_list or not row.get("transcription"):
            continue
        cid = f"reazon-{idx:03d}"
        if idx < 20:
            rel = f"ja/{cid}.wav"
            dest = OUT_ROOT / rel
            if not dest.is_file():
                download_as_pcm16_wav(audio_list[0]["src"], dest)
            entry = {"id": cid, "language": "ja", "speaker": f"ja-unk-{idx:03d}", "role": "unknown",
                     "split": "test", "text": row["transcription"].strip(), "wav": rel}
            manifest["sv_ja"].append(entry)
            manifest["asr_eval"].append(entry)
        else:
            rel = f"cohort/ja/{cid}.wav"
            dest = OUT_ROOT / rel
            if not dest.is_file():
                download_as_pcm16_wav(audio_list[0]["src"], dest)
            manifest["cohort"]["ja"].append(rel)

    # 3. Chinese ASR eval from PolyAI/minds14 zh-CN (real spontaneous Chinese queries)
    zh_rows = fetch_rows("PolyAI/minds14", "zh-CN", "train", 0, 20)
    for idx, item in enumerate(zh_rows):
        row = item["row"]
        audio_list = row.get("audio") or []
        if not audio_list or not row.get("transcription"):
            continue
        cid = f"minds14-zh-{idx:03d}"
        rel = f"zh/{cid}.wav"
        dest = OUT_ROOT / rel
        if not dest.is_file():
            download_as_pcm16_wav(audio_list[0]["src"], dest)
        manifest["asr_eval"].append({
            "id": cid, "language": "zh", "speaker": f"zh-minds14-{idx:03d}",
            "text": row["transcription"].strip(), "wav": rel,
        })

    manifest_path = OUT_ROOT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {manifest_path}: asr_eval={len(manifest['asr_eval'])}, sv_en={len(manifest['sv_en'])}, "
          f"sv_ja={len(manifest['sv_ja'])}, cohort_en={len(manifest['cohort']['en'])}, cohort_ja={len(manifest['cohort']['ja'])}")


if __name__ == "__main__":
    main()
