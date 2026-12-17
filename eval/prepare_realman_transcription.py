"""Prepare the fixed RealMAN office transcription pairs for Recorder's diagnostic evaluator."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from calibrate_voiceprints import RATE, pack_wave
from evaluate_realman_voiceprints import METADATA, REVISION, prepare_recordings, select_recordings, verify_input


TRANSCRIPT_SHA256 = "5daba0aefd8f557af995b184e87259e8383e165c14915bdb53669c23a04fc2ba"
TRANSCRIPT_LINE = re.compile(r"(.*?)\s*\((SP?\d{4}-(?:\d{4}|P\d{4}W\d{4}))\)\s*")
DATASET = "https://huggingface.co/datasets/AISHELL/RealMAN"


def read_transcripts(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != TRANSCRIPT_SHA256:
        raise ValueError("Transcripts differ from the pinned RealMAN revision.")
    transcripts = {}
    for line in source.decode("utf-8-sig").splitlines():
        match = TRANSCRIPT_LINE.fullmatch(line)
        if not match or match[2] in transcripts:
            raise ValueError("Invalid or duplicate RealMAN transcript entry.")
        transcripts[match[2]] = "".join(match[1].split())
    return transcripts


def prepare(archives, transcription, output):
    metadata = archives / METADATA
    metadata_digest = verify_input(metadata)
    transcripts = read_transcripts(transcription)
    _, groups = select_recordings(metadata)
    recordings = [item for group in groups.values() for item in group]
    group_names = {item.filename: group for group, items in groups.items() for item in items}
    variants = {
        condition: prepare_recordings(archives, recordings, condition) for condition in ("raw", "mixed_noise")
    }

    wav_dir = output / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    cases, evidence = [], {}
    for condition, (clips, _) in variants.items():
        for item in recordings:
            speaker, suffix = item.filename.rsplit("_", 2)[-2:]
            text_key = f"S{speaker}-{suffix}"
            sentence = transcripts.get(text_key, "")
            if speaker != item.speaker or not sentence:
                raise ValueError(f"Missing RealMAN transcript for {item.filename}.")
            key = f"{condition}--{item.filename}"
            samples, _ = clips[item.filename]
            pcm = samples.tobytes()
            wav = pack_wave(pcm)
            duration = (samples.size * 1000 + RATE // 2) // RATE
            digest = hashlib.sha256(wav).hexdigest()
            (wav_dir / f"{key}.wav").write_bytes(wav)
            group = group_names[item.filename]
            cases.append({
                "id": key, "duration_ms": duration, "source_sha256": digest, "recorded_on": None,
                "scenarios": ["single", group, condition],
                "environment": f"RealMAN {item.room}", "device": "RealMAN array, channel 0",
                "distance_cm": item.distance_cm, "participants": ["speaker"],
                "segments": [{"start_ms": 0, "end_ms": duration, "speaker": "speaker", "text": sentence}],
            })
            evidence[key] = {
                "group": group, "pair_id": item.filename, "condition": condition,
                "source_member": item.archive_path(), "reference_utterance": text_key,
                "source_audio_sha256": digest, "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
                "distance_cm": item.distance_cm,
            }
    corpus = {"version": 1, "source": {"name": "RealMAN static speech in office rooms",
                                      "revision": REVISION, "url": DATASET}, "cases": cases}
    inputs = {
        "metadata_sha256": metadata_digest, "transcriptions_sha256": TRANSCRIPT_SHA256,
        "archives": {condition: sources for condition, (_, sources) in variants.items()}, "samples": evidence,
        "reference_timing": "Utterance transcripts cover each clip. Use for CER and transcript coverage.",
    }
    for name, value in (("corpus.json", corpus), ("inputs.json", inputs)):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("transcripts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        prepare(args.archives, args.transcripts, args.output)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
