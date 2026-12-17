"""Check whether short model-labelled turns can supply a reliable voice-match probe."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import wave

from calibrate_voiceprints import RATE, Trial, extract_with_outcome, pack_wave
from evaluate_recordings import reference_voice
from evaluate_voice_gallery import counts, train_threshold
from speaker_tracks import _activity_intervals, parse_activity
from voice_match import cosine_scores
from voiceprint import MIN_SAMPLE_MS


MIN_SOURCE_GAP_MS = 300
MAX_SOURCE_GAP_MS = 30_000
MIN_FRAGMENT_MS = 1_000
GAP_IN_JOIN_MS = 150
FIRST_PROBE_MS = 495_000
GALLERY_END_MS = 480_000
REFERENCE_DURATION_MS = 4_000
MAX_REFERENCES_PER_PERSON = 5


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_pcm(wav, start, end):
    wav.setpos(start * RATE // 1000)
    pcm = wav.readframes((end - start) * RATE // 1000)
    assert len(pcm) == (end - start) * RATE // 1000 * 2
    return pcm


def is_exclusive(rows, selected):
    return not any(row["speaker"] not in (None, selected["speaker"])
                   and min(row["end_ms"], selected["end_ms"]) - max(row["start_ms"], selected["start_ms"]) > 0
                   for row in rows)


def short_turns(hypothesis):
    return sorted((row for row in hypothesis if row["speaker"] and row["start_ms"] >= FIRST_PROBE_MS
                   and MIN_FRAGMENT_MS <= row["end_ms"]-row["start_ms"] < MIN_SAMPLE_MS
                   and is_exclusive(hypothesis, row)), key=lambda row: (row["start_ms"], row["end_ms"]))


def select_pairs(turns):
    by_label = defaultdict(list)
    for row in turns:
        by_label[row["speaker"]].append(row)
    for label, rows in sorted(by_label.items()):
        # Consume each fragment at most once and choose without consulting the reference annotations.
        first = None
        for row in rows:
            if first is not None:
                gap = row["start_ms"] - first["end_ms"]
                duration = first["end_ms"] - first["start_ms"] + row["end_ms"] - row["start_ms"]
                if MIN_SOURCE_GAP_MS < gap <= MAX_SOURCE_GAP_MS and duration >= MIN_SAMPLE_MS:
                    yield label, [(first["start_ms"], first["end_ms"]), (row["start_ms"], row["end_ms"])]
                    first = None
                    continue
            first = row


def select_mixed_controls(turns, reference):
    pure = []
    for row in turns:
        start, end = row["start_ms"], row["end_ms"]
        if speaker := reference_voice(reference, start, end, None, 700).get("reference_speaker"):
            pure.append((start, end, speaker))
    used = set()
    for index, (start, end, speaker) in enumerate(pure):
        if index in used:
            continue
        for other_index in range(index+1, len(pure)):
            other_start, other_end, other_speaker = pure[other_index]
            gap = other_start-end
            if gap > MAX_SOURCE_GAP_MS:
                break
            if (other_index not in used and other_speaker != speaker and gap > MIN_SOURCE_GAP_MS
                    and end-start+other_end-other_start >= MIN_SAMPLE_MS):
                used.add(other_index)
                yield [(start, end), (other_start, other_end)]
                break


def confirmed_track(activity, bounds):
    start, end = bounds
    active = Counter()
    for left, right, speaker in activity:
        if left >= end:
            break
        if right > start:
            active[speaker] += min(right, end)-max(left, start)
    if len(active) != 1:
        return None
    speaker, duration = next(iter(active.items()))
    return speaker if speaker is not None and duration * 2 >= end-start else None


def assessment(wav, bounds=None):
    value = extract_with_outcome(wav, probe=bounds)
    return {"quality": value.rejection or "accepted", "version": value.version}, value.embedding


def identify(reference, spans):
    annotated = [reference_voice(reference, *span, None, 700) for span in spans]
    aliases = [r.get("reference_speaker") for r in annotated]
    if None not in aliases:
        return ("same_speaker" if len(set(aliases)) == 1 else "different_speakers"), aliases
    return "unclear_or_overlapping", aliases


def assess_pair(wav, reference, activity, label, spans, gallery):
    parts = [source_pcm(wav, *bounds) for bounds in spans]
    joined = pack_wave((b"\x00\x00" * (GAP_IN_JOIN_MS * RATE // 1000)).join(parts))
    result, vector = assessment(joined)
    truth, speakers = identify(reference, spans)
    tracks = [confirmed_track(activity, span) for span in spans]
    output = {"model_label": label, "tracks": tracks,
              "same_original_track": tracks[0] is not None and tracks[0] == tracks[1], "source_spans_ms": spans, "joined_sha256": sha256(joined).hexdigest(),
              "reference_state": truth, "reference_speakers": speakers, **result}
    if vector is not None:
        ids = sorted(gallery)
        values = cosine_scores({"version": 1, "probe": vector, "references": [gallery[name] for name in ids]})["scores"]
        ranking = sorted(zip(ids, values, strict=True), key=lambda pair: (-pair[1], pair[0]))
        output.update(top_reference=ranking[0][0], score=ranking[0][1], gap=ranking[0][1]-ranking[1][1])
        if truth == "same_speaker":
            output["expected"] = "known" if speakers[0] in gallery else "unknown"
            if output["expected"] == "known":
                output["correct_top_rank"] = ranking[0][0] == speakers[0]
    return output


def choose_reference(wav, reference, speaker):
    attempts = []
    for row in reference:
        if (row["speaker"] != speaker or row["start_ms"] >= GALLERY_END_MS or
                row["end_ms"] - row["start_ms"] < REFERENCE_DURATION_MS):
            continue
        start, end = row["start_ms"], row["start_ms"] + REFERENCE_DURATION_MS
        if end > GALLERY_END_MS or not is_exclusive(reference, {"speaker": speaker, "start_ms": start, "end_ms": end}):
            continue
        payload = pack_wave(source_pcm(wav, start, end))
        result, vector = assessment(payload)
        attempts.append({"span_ms": [start, end], "wav_sha256": sha256(payload).hexdigest(), **result})
        if vector is not None or len(attempts) >= MAX_REFERENCES_PER_PERSON:
            return attempts, vector
    return attempts, None


def study(name, wav_path, references, hypothesis_path, tracks_path):
    wav_path, references, hypothesis_path, tracks_path = map(Path, (wav_path, references, hypothesis_path, tracks_path))
    labels = json.loads(references.read_bytes())
    if "cases" in labels:
        case, = labels["cases"]
        reference = case["segments"]
    else:
        case = labels
        reference = case["reference"]
    hypothesis = json.loads(hypothesis_path.read_bytes())
    if isinstance(hypothesis, dict):
        hypothesis = hypothesis["hypothesis"]
    wav_hash = digest(wav_path)
    assert wav_hash == case["source_sha256"], (name, wav_hash)
    audio_seconds = case["duration_ms"] / 1000
    all_people = sorted({row["speaker"] for row in reference})
    eligible = sorted({row["speaker"] for row in reference if
                       row["start_ms"]+REFERENCE_DURATION_MS <= min(row["end_ms"], GALLERY_END_MS)
                       and is_exclusive(reference, {**row, "end_ms": row["start_ms"]+REFERENCE_DURATION_MS})})
    reference_people = eligible[:2]
    gallery, enrollments = {}, {}
    track_document = json.loads(tracks_path.read_bytes())
    if "segments" in track_document:
        tracks = parse_activity(track_document, case["duration_ms"])
    else:
        if track_document.get("duration_ms") != case["duration_ms"]:
            raise ValueError("The independent tracks do not span the source recording.")
        tracks = track_document["tracks"]
    activity = list(_activity_intervals(tracks))
    turns = short_turns(hypothesis)
    all_pairs = list(select_pairs(turns))
    if not all_pairs:
        raise ValueError(f"{name} has no pairs of short turns that meet the diagnostic selection rules.")
    print(name, "planned blinded pairs", len(all_pairs), flush=True)
    with wave.open(str(wav_path), "rb") as wav:
        assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (RATE, 2, 1)
        assert abs(wav.getnframes()/RATE - audio_seconds) <= .001
        for speaker in reference_people:
            attempts, vector = choose_reference(wav, reference, speaker)
            enrollments[speaker] = attempts
            if vector is not None:
                gallery[speaker] = vector
        assert len(gallery) >= 2, (name, enrollments)
        results = []
        for index, (label, bounds) in enumerate(all_pairs, 1):
            results.append(assess_pair(wav, reference, activity, label, bounds, gallery))
            if index % 25 == 0:
                print(name, "completed", index, flush=True)
        mixed_controls = [assess_pair(wav, reference, activity, None, bounds, gallery)
                          for bounds in select_mixed_controls(turns, reference)]
        assert all(row["reference_state"] == "different_speakers" for row in mixed_controls)
        short_control, _ = assessment(pack_wave(source_pcm(wav, *all_pairs[0][1][0])))
        assert short_control["quality"] == "voice_sample_duration"
    versions = {tuple(row["version"]) for attempts in enrollments.values() for row in attempts}
    versions.update(tuple(row["version"]) for row in results + mixed_controls)
    versions.add(tuple(short_control["version"]))
    assert len(versions) == 1, versions
    return {"session": name, "source_wav_sha256": wav_hash, "reference_sha256": digest(references),
            "hypothesis_sha256": digest(hypothesis_path), "independent_tracks_sha256": digest(tracks_path),
            "inference_version": list(versions.pop()), "short_control": short_control,
            "raw_hypothesis_segments": len(hypothesis), "actual_reference_speakers": len(all_people),
            "enrollment_attempts": enrollments, "gallery_speakers": sorted(gallery), "pairs": results,
            "mixed_controls": mixed_controls}


def summarize(rows, require_original_track=False):
    by_reference = Counter(row["reference_state"] for row in rows)
    passed = [row for row in rows if row["quality"] == "accepted" and
              (not require_original_track or row["same_original_track"])]
    return {"pairs": len(rows), "by_reference": dict(by_reference),
            "accepted_by_reference": dict(Counter(row["reference_state"] for row in passed)),
            "reasons_from_voiceprint_service": dict(Counter(row["quality"] for row in rows)),
            "quality_passed_but_missing_shared_track": sum(row["quality"] == "accepted" and not row["same_original_track"]
                                                           for row in rows),
            "known_scored": sum(row.get("expected") == "known" for row in passed),
            "known_top_rank_correct": sum(row.get("correct_top_rank", False) for row in passed),
            "unknown_scored": sum(row.get("expected") == "unknown" for row in passed)}


def threshold_comparison(calibration, holdout, require_original_track):
    def trials(rows):
        results = []
        for row in rows:
            if row["reference_state"] != "same_speaker":
                continue
            known = row["reference_speakers"][0] in row["gallery_speakers"]
            can_score = row["quality"] == "accepted" and (not require_original_track or row["same_original_track"])
            results.append(Trial(known, row.get("correct_top_rank", False) and can_score,
                                 row.get("score") if can_score else None, row.get("gap") if can_score else None, None))
        return results
    calibration_trials = trials(calibration)
    threshold = train_threshold(calibration_trials)
    return {"diagnostic_cutoffs": threshold, "calibration": counts(calibration_trials, threshold),
            "holdout": counts(trials(holdout), threshold)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meeting", action="append", required=True, nargs=5,
                        metavar=("ID", "WAV", "REFERENCE", "HYPOTHESIS", "TRACKS"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if len(args.meeting) != 2:
        parser.error("Provide two distinct meetings, with the calibration meeting first.")
    if args.meeting[0][0] == args.meeting[1][0]:
        parser.error("Calibration and holdout must use different recordings.")
    meetings = [study(*item) for item in args.meeting]
    if meetings[0]["source_wav_sha256"] == meetings[1]["source_wav_sha256"]:
        parser.error("Calibration and holdout must use different audio.")
    rows = [row for meeting in meetings for row in meeting["pairs"]]
    controls = [row for meeting in meetings for row in meeting["mixed_controls"]]
    trials = [[{**row, "gallery_speakers": meeting["gallery_speakers"]} for row in meeting["pairs"]] for meeting in meetings]
    report = {"scope": "public same-session diagnostic using normal Runtime speaker labels and the live voiceprint API",
              "dataset": "https://www.openslr.org/111/",
              "parameters": {"min_fragment_ms": MIN_FRAGMENT_MS, "min_contiguous_sample_ms": MIN_SAMPLE_MS,
                             "source_gap_ms_exclusive_min": MIN_SOURCE_GAP_MS, "source_gap_ms_max": MAX_SOURCE_GAP_MS,
                             "inserted_silence_ms": GAP_IN_JOIN_MS, "gallery_end_ms": GALLERY_END_MS,
                             "first_probe_ms": FIRST_PROBE_MS, "reference_duration_ms": REFERENCE_DURATION_MS},
              "method": {"enrollment": "Use the first two reference speaker IDs with a clean four-second turn before 8:00.",
                         "candidate": "Pair distinct 1.0 to <2.2 second turns with the same ASR speaker label after 8:15 and at most 30 seconds between turns. Join their PCM with 150ms silence.",
                         "original_track_check": "Require the same independently generated speaker track with exclusive activity covering at least half of each source fragment. Use the original recording tracks, never tracks created from the joined audio.",
                         "controls": "Choose pairs using different reference speakers, with the same limits on duration and gap.",
                         "threshold_comparison": "Fit cutoffs only on the first public meeting and freeze them for the second. This does not produce a deployment calibration profile."},
              "individual_turns_below_duration_minimum": 2*len(rows),
              "automatic_pairs": summarize(rows), "automatic_pairs_with_original_track_check": summarize(rows, True),
              "mixed_controls": summarize(controls), "mixed_controls_with_original_track_check": summarize(controls, True),
              "threshold_comparison": {"joined": threshold_comparison(*trials, False),
                                       "with_original_track_check": threshold_comparison(*trials, True)},
              "meetings": meetings}
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)+"\n")
    print(json.dumps({key: value for key, value in report.items() if key != "meetings"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
