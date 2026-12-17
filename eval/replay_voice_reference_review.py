"""Replay manual reference ranking on a frozen 3D-Speaker device enrollment study."""

import argparse
from collections import Counter
import json
from pathlib import Path

from evaluate_3dspeaker_distance import ARCHIVE_MD5, Clip, assess_audio, digest
from evaluate_voice_reference_review import compare_reference


def compare_trials(view, policy, vectors):
    gallery = view["gallery"][policy]
    totals = Counter(known=0, unknown=0, original_correct=0, reviewed_correct=0, lost_correct=0,
                     unknown_reference_changes=0, known_quality_rejected=0, unknown_quality_rejected=0)
    changes = []
    for trial in view["trials"]:
        speaker, probe = trial["speaker"], trial["probe"]
        known = speaker in gallery
        if known != trial["known"]:
            raise ValueError("Enrollment and trial speaker groups differ.")
        group = "known" if known else "unknown"
        if not probe:
            totals[group + "_quality_rejected"] += 1
            continue
        result = compare_reference(gallery, vectors, probe)
        raw, baseline = result["original"], trial["results"][policy]
        # Enrollment coefficients use float32 in storage. Allow round-off only.
        if raw["person"] != baseline["leader"] or abs(raw["score"] - baseline["score"]) > 1e-6:
            raise ValueError("Original reference changed for " + probe)
        before = raw["person"] == speaker
        after = result["reference"] == speaker
        totals[group] += 1
        totals["original_correct"] += before
        totals["reviewed_correct"] += after
        totals["lost_correct"] += before and not after
        totals["unknown_reference_changes"] += not known and result["changed"]
        if result["changed"]:
            changes.append(dict(sample=probe, known=known, speaker=speaker, **result))
    totals["no_enrollment"] = sum(view["omitted_trials_no_initial_enrollment"].values())
    return dict(totals=dict(totals), changes=changes)


def replay(archive, source):
    study = json.loads(source.read_bytes())
    if study["archive_md5"] != ARCHIVE_MD5 or digest(archive, "md5") != ARCHIVE_MD5:
        raise ValueError("Unexpected 3D-Speaker audio archive.")
    views = {f"{group}/{key}": view for group in ("original", "independent")
             for key, view in study[group]["views"].items()}
    used = {trial["probe"] for view in views.values() for trial in view["trials"] if trial["probe"]}
    used.update(name for view in views.values() for gallery in view["gallery"].values()
                for refs in gallery.values() for name in refs)
    audio = {name: study["audio"][name] for name in sorted(used)}
    clips = [Clip(name, row["speaker"], row["utterance"], row["device"], row["distance_cm"])
             for name, row in audio.items()]
    checked, vectors, version = assess_audio(archive, clips, include_weights=True)
    if list(version) != study["version"] or checked != audio or len({row["wav_sha256"] for row in checked.values()}) != len(clips):
        raise ValueError("Model, WAV, quality or selection changed, or a WAV was repeated.")
    results = {f"{key}/{policy}": compare_trials(view, policy, vectors)
               for key, view in views.items() for policy in view["gallery"]}
    return dict(source_sha256=digest(source, "sha256"), model=version, checked_clips=len(clips),
                mode="Frozen reference ranking only. People and trials overlap between policies. No identity decisions.",
                results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("archive", "study", "report"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    if args.report.resolve() in (args.study.resolve(), args.archive.resolve()):
        parser.error("Choose a separate output file.")
    result = replay(args.archive, args.study)
    args.report.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    for key, view in result["results"].items():
        print(key, view["totals"])
