"""Compare manifest calendar days with Recorder's capture timestamps."""

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from evaluation_errors import EvaluationError, Issue


def parse_time_zone(name):
    if not isinstance(name, str) or not name:
        raise EvaluationError(Issue.INVALID_TIME_ZONE)
    try:
        return ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError):
        raise EvaluationError(Issue.INVALID_TIME_ZONE) from None


def recording_day(recorded_at_ms, time_zone, sample):
    if recorded_at_ms is None or (type(recorded_at_ms) is int and recorded_at_ms == 0):
        return None
    if type(recorded_at_ms) is not int or recorded_at_ms < 0:
        raise EvaluationError(Issue.INVALID_CAPTURE_TIMESTAMP, case=sample)
    try:
        return datetime.fromtimestamp(recorded_at_ms // 1000, time_zone).date()
    except (OSError, OverflowError, ValueError):
        raise EvaluationError(Issue.INVALID_CAPTURE_TIMESTAMP, case=sample) from None


def check_recording_date(day, recorded_at_ms, time_zone, sample):
    recorded_day = recording_day(recorded_at_ms, time_zone, sample)
    if recorded_day is None:
        return None
    if recorded_day != day:
        raise EvaluationError(Issue.RECORDING_DATE_MISMATCH, case=sample, zone=time_zone.key, day=recorded_day)
    return recorded_at_ms
