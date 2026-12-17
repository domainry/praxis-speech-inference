import math
from bisect import bisect_right
from collections import Counter, defaultdict

from scipy.optimize import linear_sum_assignment


def parse_activity(document, duration_ms=None):
    if not isinstance(document, dict) or not isinstance(document.get("segments"), list):
        raise ValueError("说话人轨道缺少区间。")
    spans = []
    for item in document["segments"]:
        if not isinstance(item, dict):
            raise ValueError("说话人轨道的区间无效。")
        start, end, speaker = (item.get(key) for key in ("start", "end", "speaker"))
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end
                or type(speaker) is not int or speaker <= 0):
            raise ValueError("说话人轨道的时间或编号无效。")
        start_ms, end_ms = round(start * 1000), round(end * 1000)
        if duration_ms is not None:
            end_ms = min(end_ms, duration_ms)
        if start_ms < end_ms:
            spans.append({"start_ms": start_ms, "end_ms": end_ms, "speaker": str(speaker)})
    return spans


def _active_spans(rows):
    events = defaultdict(list)
    for row in rows:
        if row["end_ms"] > row["start_ms"]:
            events[row["start_ms"]].append((row["speaker"], 1))
            events[row["end_ms"]].append((row["speaker"], -1))
    active = Counter()
    cursor = 0
    for time, changes in sorted(events.items()):
        if time > cursor and active:
            yield cursor, time, tuple(active)
        for speaker, change in changes:
            active[speaker] += change
            if active[speaker] == 0:
                del active[speaker]
        cursor = time


def _activity_intervals(rows):
    for start, end, speakers in _active_spans(rows):
        yield start, end, speakers[0] if len(speakers) == 1 else None


def exclusive_intervals(rows):
    for start, end, speaker in _activity_intervals(rows):
        if speaker is not None and speaker != "":
            yield start, end, speaker


def simultaneous_intervals(rows, minimum_ms):
    intervals = []
    for start, end, active in _active_spans(rows):
        if len(active) < 2:
            continue
        if intervals and intervals[-1]["end_ms"] == start:
            intervals[-1]["end_ms"] = end
        else:
            intervals.append({"start_ms": start, "end_ms": end})
    return [span for span in intervals if span["end_ms"] - span["start_ms"] >= minimum_ms]


def voice_activity_conflicts(rows, start_ms, end_ms, minimum_ms):
    solo_speakers = set()
    prior_end, prior_speaker, run_start = start_ms, None, start_ms
    for left, right, speaker in _activity_intervals(rows):
        left, right = max(left, start_ms), min(right, end_ms)
        if left >= right:
            continue
        if left != prior_end or speaker != prior_speaker:
            run_start = left
        prior_end, prior_speaker = right, speaker
        if right - run_start < minimum_ms:
            continue
        if speaker is None:
            return True, False
        solo_speakers.add(speaker)
    return False, len(solo_speakers) > 1


def maximum_overlap_mapping(overlaps):
    if not overlaps:
        return {}, 0
    expected = sorted({left for left, _ in overlaps})
    actual = sorted({right for _, right in overlaps})
    weights = [[overlaps[left, right] for right in actual] for left in expected]
    rows, cols = linear_sum_assignment(weights, maximize=True)
    mapping = {expected[i]: actual[j] for i, j in zip(rows, cols) if weights[i][j]}
    return mapping, sum(overlaps[pair] for pair in mapping.items())


def _covered_intervals(intervals, ends, start, end):
    if start >= end:
        return
    for index in range(bisect_right(ends, start), len(intervals)):
        left, right, label = intervals[index]
        if left >= end:
            break
        yield label, min(end, right) - max(start, left)


def _solo_votes(solo, ends, start, end):
    votes = Counter()
    for label, duration in _covered_intervals(solo, ends, start, end):
        votes[label] += duration
    return votes


def solo_speaker(solo, ends, start, end, *, require_majority=True):
    """A word can nominate a boundary. A whole turn also needs majority coverage."""
    votes = _solo_votes(solo, ends, start, end)
    if len(votes) != 1:
        return None
    speaker, duration = next(iter(votes.items()))
    return speaker if not require_majority or duration * 2 > end - start else None


def matched_speaker_times(reference, hypothesis, mapping):
    """Union coverage per reference turn, using the recording's DER assignment."""
    tracks = defaultdict(list)
    for start, end, speakers in _active_spans(hypothesis):
        for speaker in speakers:
            if speaker is not None:
                tracks[speaker].append((start, end, speaker))
    ends = {label: [right for _, right, _ in spans] for label, spans in tracks.items()}
    for turn in reference:
        label = mapping.get(turn["speaker"])
        covered = _covered_intervals(tracks.get(label, ()), ends.get(label, ()), turn["start_ms"], turn["end_ms"])
        yield sum(duration for _, duration in covered)


def _global_labels(hypothesis, solo, ends):
    intervals = defaultdict(list)
    for row in hypothesis:
        if row["speaker"] is not None:
            intervals[row["speaker"]].append((row["start_ms"], row["end_ms"]))
    weights = Counter()
    for speaker, spans in intervals.items():
        covered_until = 0
        for start, end in sorted(spans):
            # Overlapping ASR sentences with the same label contribute once.
            for label, time in _solo_votes(solo, ends, max(start, covered_until), end).items():
                weights[speaker, label] += time
            covered_until = max(covered_until, end)
    mapping, _ = maximum_overlap_mapping(weights)
    return mapping


def _recover_turn_changes(attributed, active, anchors, direct):
    """Resolve a tie only where one solo turn gives way to another."""
    # Overlapping detections of the same voice must not create artificial edges.
    spans = []
    for start, end, speakers in active:
        voices = frozenset(speakers)
        if spans and spans[-1][1] == start and spans[-1][2] == voices:
            start = spans.pop()[0]
        spans.append((start, end, voices))
    ends = [end for _, end, _ in spans]

    # An anchor must fit completely in the solo turn next to the overlap.
    supported = set()
    for fragment, intervals in anchors.items():
        for start, end in intervals:
            index = bisect_right(ends, start)
            if index < len(spans):
                left, right, voices = spans[index]
                if left <= start and end <= right and len(voices) == 1:
                    supported.add((fragment, index))

    for row in attributed:
        fragment = row["speaker"]
        if fragment not in anchors:
            continue
        start, end = row["start_ms"], row["end_ms"]
        index = bisect_right(ends, start)
        if not 0 < index < len(spans) - 1:
            continue
        left, right, voices = spans[index]
        if len(voices) != 2 or start < left or end > right:
            continue
        _, before, outgoing = spans[index - 1]
        after, _, incoming = spans[index + 1]
        # A short interjection inside one uninterrupted turn is ambiguous.
        if (before != left or after != right or len(outgoing) != 1 or len(incoming) != 1
                or outgoing | incoming != voices):
            continue
        candidates = {f"track-{voice}" for voice in voices} & direct[fragment]
        if len(candidates) == 1 and ((fragment, index - 1) in supported or (fragment, index + 1) in supported):
            row["speaker"] = next(iter(candidates))


def _recover_fragments(hypothesis, attributed, solo, ends, active):
    unmapped = {row["speaker"] for row in attributed if (row["speaker"] or "").startswith("asr-")}
    if not unmapped:
        return

    mixed = [(start, end) for start, end, speakers in active if len(speakers) > 1]
    mixed_ends = [end for _, end in mixed]

    def overlaps_multiple_tracks(start, end):
        index = bisect_right(mixed_ends, start)
        return index < len(mixed) and mixed[index][0] < end

    tracks_by_fragment = defaultdict(set)
    clean_tracks = defaultdict(set)
    anchors_by_fragment = defaultdict(list)
    for original, row in zip(hypothesis, attributed):
        fragment, track = f'asr-{original["speaker"]}', row["speaker"]
        if fragment in unmapped and (track or "").startswith("track-"):
            # This fragment has no global assignment. Its other rows can only
            # have track labels from direct sentence-level evidence.
            tracks_by_fragment[fragment].add(track)
            start, end = row["start_ms"], row["end_ms"]
            if not overlaps_multiple_tracks(start, end):
                anchors_by_fragment[fragment].append((start, end))
                clean_tracks[fragment].add(track)

    confirmed = {}
    turn_anchors = {}
    for fragment, anchors in anchors_by_fragment.items():
        tracks = tracks_by_fragment[fragment]
        # Require two nonoverlapping corroborating sentences. Duplicate or
        # nested timestamps cannot make a single sentence count twice.
        if min(end for _, end in anchors) > max(start for start, _ in anchors):
            continue
        if len(tracks) == 1:
            confirmed[fragment] = next(iter(tracks))
        if len(clean_tracks[fragment]) == 1:
            turn_anchors[fragment] = anchors

    for row in attributed:
        track = confirmed.get(row["speaker"])
        start, end = row["start_ms"], row["end_ms"]
        if track is None or overlaps_multiple_tracks(start, end):
            continue
        if all(f"track-{speaker}" == track for speaker in _solo_votes(solo, ends, start, end)):
            row["speaker"] = track
    if turn_anchors and mixed:
        _recover_turn_changes(attributed, active, turn_anchors, tracks_by_fragment)


def _recover_majority_tracks(attributed, active):
    ends = [end for _, end, _ in active]
    for row in attributed:
        if not (row["speaker"] or "").startswith("asr-"):
            continue
        start, end = row["start_ms"], row["end_ms"]
        votes = Counter()
        for speakers, duration in _covered_intervals(active, ends, start, end):
            for speaker in speakers:
                if speaker:
                    votes[speaker] += duration
        ranked = votes.most_common(2)
        if ranked:
            speaker, duration = ranked[0]
            if duration * 2 > end - start and (len(ranked) == 1 or duration > ranked[1][1]):
                row["speaker"] = f"track-{speaker}"


def with_activity_labels(hypothesis, activity, *, require_single_track=False, recover_fragments=False):
    active = list(_active_spans(activity))
    solo = [(start, end, speakers[0]) for start, end, speakers in active if len(speakers) == 1 and speakers[0]]
    ends = [end for _, end, _ in solo]
    default_labels = _global_labels(hypothesis, solo, ends)
    attributed = []
    for row in hypothesis:
        start, end = row["start_ms"], row["end_ms"]
        votes = _solo_votes(solo, ends, start, end)
        speaker = row["speaker"]
        track = default_labels.get(speaker)
        # Keep the recording-level mapping when a sentence spans successive speakers.
        if not require_single_track or len(votes) == 1:
            track = next((label for label, time in votes.items() if time * 2 > end - start), track)
        if track is not None:
            speaker = f"track-{track}"
        elif speaker is not None:
            speaker = f"asr-{speaker}"
        attributed.append(dict(row, speaker=speaker))
    if recover_fragments:
        _recover_fragments(hypothesis, attributed, solo, ends, active)
        _recover_majority_tracks(attributed, active)
    return attributed


def attribute_transcript(segments, activity, *, recover_fragments=False):
    hypothesis = [dict(row, speaker=row["speaker_local_id"]) for row in segments]
    labels = {}
    result = []
    attributed = with_activity_labels(hypothesis, activity, require_single_track=True, recover_fragments=recover_fragments)
    for source, row in zip(segments, attributed):
        label = row["speaker"]
        identifier = None if label is None else labels.setdefault(label, str(len(labels)))
        result.append(dict(source, speaker_local_id=identifier))
    return result
