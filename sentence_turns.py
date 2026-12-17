import unicodedata
from collections import Counter
from typing import NamedTuple

from speaker_tracks import attribute_transcript, exclusive_intervals, maximum_overlap_mapping, solo_speaker


class Word(NamedTuple):
    offset: int
    start: int
    end: int


def aligned_words(segment, raw_text, timestamps):
    # Validate the complete alignment before cutting any part of the sentence.
    if not isinstance(raw_text, str) or not isinstance(timestamps, list):
        return []
    tokens = raw_text.split()
    if not tokens or len(tokens) != len(timestamps):
        return []

    text = segment["text"]
    cursor = 0
    previous_end = segment["start_ms"]
    words = []
    for token, timing in zip(tokens, timestamps):
        if (not isinstance(timing, (list, tuple)) or len(timing) != 2
                or any(type(value) is not int for value in timing)):
            return []
        start, end = timing
        if not previous_end <= start < end <= segment["end_ms"]:
            return []
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if text[cursor:cursor + len(token)].casefold() != token.casefold():
            return []
        words.append(Word(cursor, start, end))
        cursor += len(token)
        previous_end = end

    if any(not (char.isspace() or unicodedata.category(char).startswith("P")) for char in text[cursor:]):
        return []
    return words


def _fragments(segment, boundaries):
    if not boundaries:
        return [segment]
    text = segment["text"]
    fragments = []
    offset, start = 0, segment["start_ms"]
    for previous, current in boundaries:
        fragments.append(dict(segment, start_ms=start, end_ms=previous.end,
                              text=text[offset:current.offset].rstrip()))
        offset, start = current.offset, current.start
    fragments.append(dict(segment, start_ms=start, text=text[offset:]))
    return fragments


def split_sentence_at_silence(segment, raw_text, timestamps, silence_ms, pause_is_silent):
    words = aligned_words(segment, raw_text, timestamps)
    boundaries = [(a, b) for a, b in zip(words, words[1:])
                  if b.start - a.end >= silence_ms and pause_is_silent(a.end, b.start)]
    return _fragments(segment, boundaries)


def _track_fragments(segment, words, solo, ends, silence_ms):
    # A gap can hide a speaker who had no decoded words. Never transfer an
    # adjacent word to that speaker or create a transcript from activity alone.
    boundaries = []
    for left, right in zip(words, words[1:]):
        if right.start <= left.end:
            continue
        before = solo_speaker(solo, ends, left.start, left.end, require_majority=False)
        after = solo_speaker(solo, ends, right.start, right.end, require_majority=False)
        if before is None or after is None:
            continue
        if before != after:
            boundaries.append((left, right))
        elif (right.start - left.end >= silence_ms
              and solo_speaker(solo, ends, left.end, right.start) != before):
            # Keep separate utterances individually playable even if the
            # native model reused the same label after a break.
            boundaries.append((left, right))

    parts = _fragments(segment, boundaries)
    labels = {solo_speaker(solo, ends, row["start_ms"], row["end_ms"]) for row in parts}
    if None in labels or len(labels) < 2:
        return [segment]
    return parts


def _untranscribed_turn(left, right, activity, solo, ends):
    start, end = left["end_ms"], right["start_ms"]
    # Only retry one complete intervening turn, never a tail of either neighbour.
    enclosed = [t for t in activity if start <= t["start_ms"] and t["end_ms"] <= end]
    if len(enclosed) != 1:
        return None
    turn = enclosed[0]
    speaker = turn["speaker"]
    neighbours = {solo_speaker(solo, ends, row["start_ms"], row["end_ms"]) for row in (left, right)}
    if speaker in neighbours:
        return None
    spans = [(a, b) for a, b, label in solo
             if label == speaker and turn["start_ms"] <= a and b <= turn["end_ms"]]
    if len(spans) != 1:
        return None
    full = turn["start_ms"], turn["end_ms"]
    core, = spans
    if full == core or (core[1] - core[0]) * 2 <= full[1] - full[0]:
        return None
    return core, full


def _letters(row):
    return "".join(c for c in row["text"].casefold() if c.isalnum())


def _confirmed_turn(decode_clip, bounds, left, right):
    core, full = bounds
    first = decode_clip(*core)
    if not first:
        return None
    text = _letters(first)
    if len(text) < 2 or text in _letters(left) or text in _letters(right):
        return None
    second = decode_clip(*full)
    if not second or _letters(second) != text:
        return None
    common = min(first["end_ms"], second["end_ms"]) - max(first["start_ms"], second["start_ms"])
    if common * 2 <= max(row["end_ms"] - row["start_ms"] for row in (first, second)):
        return None
    return first


def _recover_gap(pairs, segments, silence_ms, activity, solo, ends, decode_clip):
    # Bound extra model work to two reads of at most five seconds per recording.
    for left, right in pairs:
        start, end = left["end_ms"], right["start_ms"]
        if not silence_ms <= end - start <= 5000:
            continue
        if any(row["start_ms"] < end and row["end_ms"] > start for row in segments):
            continue
        bounds = _untranscribed_turn(left, right, activity, solo, ends)
        if bounds:
            return _confirmed_turn(decode_clip, bounds, left, right)
    return None


def _supports_existing_speakers(segments, speakers, solo, ends):
    # Each original label must keep at least one distinct, directly supported
    # turn. Counting output labels alone can hide an unrelated speaker merge.
    evidence = Counter()
    for row in segments:
        start, end = row["start_ms"], row["end_ms"]
        speaker = solo_speaker(solo, ends, start, end)
        if speaker is not None:
            evidence[row["speaker_local_id"], speaker] += 1
    mapping, _ = maximum_overlap_mapping(evidence)
    return speakers.issubset(mapping)


def recover_short_turns(sentences, silence_ms, load_activity, decode_clip=None):
    """Check for a sentence spanning several solo turns in a complete short recording."""
    speakers = {segment["speaker_local_id"] for segment, _ in sentences}
    if None in speakers:
        return None
    candidates = {}
    for index, (segment, row) in enumerate(sentences):
        words = aligned_words(segment, row.get("raw_text"), row.get("timestamp"))
        if any(b.start - a.end >= silence_ms for a, b in zip(words, words[1:])):
            candidates[index] = words
    if not candidates:
        return None

    activity = load_activity()
    solo = list(exclusive_intervals(activity))
    ends = [end for _, end, _ in solo]
    segments = []
    pairs = []
    for index, (segment, _) in enumerate(sentences):
        if index in candidates:
            parts = _track_fragments(segment, candidates[index], solo, ends, silence_ms)
            segments.extend(parts)
            pairs.extend(zip(parts, parts[1:]))
        else:
            segments.append(segment)
    if not pairs:
        return None
    if len(speakers) > 1 and not _supports_existing_speakers(segments, speakers, solo, ends):
        return None
    if decode_clip is not None:
        missing = _recover_gap(pairs, segments, silence_ms, activity, solo, ends, decode_clip)
        if missing:
            segments.append(missing)
    segments.sort(key=lambda row: (row["start_ms"], row["end_ms"]))
    return attribute_transcript(segments, activity)
