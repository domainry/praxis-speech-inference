"""Compare preview and final transcription of AISHELL-4 meeting openings on the local service."""

import argparse
import hashlib
import http.client
import io
import json
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import soundfile as sf

from evaluate_recordings import diarization, edit_distance, normalize_text, require
from server import inference_token_from_environment


DURATION_MS = 90_000
RATE = 16_000


def milliseconds(value):
    return int((Decimal(value) * 1000).to_integral_value(rounding=ROUND_HALF_UP))


def reference_turns(textgrid):
    # AISHELL-4 long TextGrid format. Keep the published text for comparison
    # with the existing Recorder diagnostics, including partial end phrases.
    rows = []
    tiers = re.split(r"(?m)^    item \[\d+\]:\s*$", textgrid)[1:]
    for tier in tiers:
        name = re.search(r'^\s*name = "([^"]+)"\s*$', tier, re.M)
        require(name is not None, "标注缺少说话人。")
        intervals = re.findall(
            r'^\s*intervals \[\d+\]:\s*xmin = ([\d.]+)\s*xmax = ([\d.]+)\s*text = "((?:[^"]|"")*)"\s*$',
            tier, re.M)
        total = re.search(r"intervals: size = (\d+)", tier)
        require(total and len(intervals) == int(total[1]), "标注区间不完整。")
        for start, end, text in intervals:
            left, right = milliseconds(start), min(DURATION_MS, milliseconds(end))
            if left < right and text.strip():
                rows.append(dict(start_ms=left, end_ms=right, speaker=name[1], text=text.replace('""', '"')))
    require(rows and normalize_text(rows), "开场没有参考发言。")
    return sorted(rows, key=lambda row: (row["start_ms"], row["end_ms"], row["speaker"]))


def opening(path):
    count = DURATION_MS * RATE // 1000
    pcm, rate = sf.read(path, frames=count, dtype="int16", always_2d=True)
    require(rate == RATE and len(pcm) == count, "需要至少 90 秒的 16 kHz 会议原音。")
    wav = io.BytesIO()
    sf.write(wav, pcm[:, 0], RATE, format="WAV", subtype="PCM_16")
    return wav.getvalue()


def request(wav, *, final):
    headers = {"Content-Type": "audio/wav"}
    if final:
        headers["X-Recording-Duration-MS"] = str(DURATION_MS)
    token = inference_token_from_environment()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    client = http.client.HTTPConnection("127.0.0.1", 8000, timeout=150)
    try:
        client.request("POST", "/v1/transcribe", body=wav, headers=headers)
        with client.getresponse() as response:
            require(response.status == 200, f"本机转录接口返回 HTTP {response.status}。")
            return json.load(response)
    finally:
        client.close()


def score(reference, response):
    rows = [dict(row, speaker=row["speaker_local_id"]) for row in response["segments"]]
    counts, _, _ = diarization(reference, rows)
    errors = sum(counts[key] for key in ("missed_ms", "false_alarm_ms", "confusion_ms"))
    expected = normalize_text(reference)
    edits = edit_distance(expected, normalize_text(rows))
    return dict(labels=len({row["speaker"] for row in rows if row["speaker"] is not None}),
                segments=len(rows), der=errors / counts["reference_speaker_ms"], cer=edits / len(expected),
                edits=edits, reference_chars=len(expected), processing_ms=response["processing_ms"],
                clustering=response["parameters"]["speaker_clustering"], **counts)


def compare(audio, grid):
    wav = opening(audio)
    annotation = grid.read_bytes()
    reference = reference_turns(annotation.decode("utf-8-sig"))
    preview = request(wav, final=False)
    final = request(wav, final=True)
    require(preview["parameters"]["components"] == final["parameters"]["components"], "两次转录的模型版本不同。")
    return dict(session=grid.stem, wav_sha256=hashlib.sha256(wav).hexdigest(),
                textgrid_sha256=hashlib.sha256(annotation).hexdigest(),
                reference_speakers=len({row["speaker"] for row in reference}),
                preview=score(reference, preview), final=score(reference, final),
                changed=preview["segments"] != final["segments"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meeting", nargs=2, action="append", required=True, type=Path,
                        metavar=("AUDIO", "TEXTGRID"))
    args = parser.parse_args()
    results = [compare(audio, grid) for audio, grid in args.meeting]
    print(json.dumps(dict(diagnostic=True, channel=1, duration_ms=DURATION_MS, meetings=results), indent=2))


if __name__ == "__main__":
    main()
