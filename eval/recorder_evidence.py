"""Read a consistent snapshot from Recorder's PostgreSQL database."""

import os
from contextlib import contextmanager
from pathlib import Path

from evaluation_errors import EvaluationError, Issue

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DATA = PROJECT_ROOT / "data" / "postgres"
LOCAL_DSN_FILE = LOCAL_DATA / ".runtime-dsn"
LOCAL_SCHEMA = "recorder_enterprise"

# Both evaluators join this to the current match row (m). A pending timer must
# target its queued revision. A completed receipt must cover the current write,
# and the action must have published the current status for the same analysis.
CURRENT_VOICE_MATCH_RECEIPT = """
    LEFT JOIN LATERAL (
        SELECT t.record_timer_id, t.status AS timer_status, j.analysis_job_id,
               t.payload_json::jsonb ->> 'probes' AS probe_candidates, completion.*,
               count(*) OVER () AS matching_timers
        FROM record_timer t
        JOIN analysis_job j ON j.tenant_id = m.tenant_id AND j.recording = m.recording AND j.deleted = FALSE
             AND j.status = 'succeeded' AND j.attempts = %s
             AND j.analysis_job_id = (t.payload_json::jsonb ->> 'analysis_job_id')
        LEFT JOIN LATERAL (
            SELECT (array_agg(o.operation_id ORDER BY o.finished_at DESC, o.operation_id DESC))[1] AS operation_id,
                   max(o.finished_at) AS finished_at,
                   max(output.fields ->> 'gallery_sha256') AS gallery_sha256,
                   count(DISTINCT output.fields ->> 'gallery_sha256') AS gallery_versions,
                   max(output.fields ->> 'selection_sha256') AS selection_sha256,
                   count(DISTINCT output.fields ->> 'selection_sha256') AS selection_versions
            FROM _operations o
            CROSS JOIN LATERAL (SELECT NULLIF(o.result_json, '')::jsonb -> 'output' AS fields) output
            WHERE o.tenant_id = t.tenant_id AND o.reference = t.record_timer_id AND o.resource_id = t.record_id
                AND o.action_key = t.target_key AND o.owner = 'action' AND o.kind = 'action.execution' AND o.status = 'succeeded'
                AND t.status IN ('leased', 'fired') AND m.status <> 'queued'
                AND o.finished_at >= GREATEST(%s, m.updated_at) AND (output.fields ->> 'status') = m.status
        ) completion ON TRUE
        WHERE t.tenant_id = m.tenant_id AND t.record_id = m.recording AND NOT t.deleted
            AND t.object_key = 'recording' AND t.target_key = 'recording.process_voice_match'
            AND (t.payload_json::jsonb ->> 'match_id') = m.speaker_voice_match_id
            AND (completion.finished_at IS NOT NULL OR (m.status = 'queued' AND
                 NULLIF(t.payload_json::jsonb ->> 'match_updated_at', '')::timestamptz = to_timestamp(m.updated_at / 1000.0)))
        ORDER BY completion.finished_at DESC NULLS LAST, t.id DESC
        LIMIT 1
    ) receipt ON TRUE
"""


def audio_root():
    configured = os.environ.get("RECORDER_AUDIO_DIR", "").strip()
    return ((PROJECT_ROOT / configured) if configured else LOCAL_DATA / "enterprise" / "audio").resolve()


def snapshot_schema(dsn_file):
    if dsn_file.resolve() == LOCAL_DSN_FILE.resolve():
        return LOCAL_SCHEMA
    return os.environ.get("DATABASE_SCHEMA", "").strip() or "public"


@contextmanager
def read_snapshot(dsn_file, *, schema=None):
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError:
        raise EvaluationError(Issue.MISSING_POSTGRES_DRIVER) from None
    try:
        dsn = dsn_file.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        raise EvaluationError(Issue.UNREADABLE_DSN) from None
    if not dsn:
        raise EvaluationError(Issue.EMPTY_DSN)
    try:
        with psycopg.connect(dsn, row_factory=dict_row, connect_timeout=5) as database:
            database.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            database.read_only = True
            # Never fall back to public when the enterprise schema is missing.
            schema = schema or snapshot_schema(dsn_file)
            database.execute("SELECT set_config('search_path', quote_ident(%s), true)", (schema,))
            actual = database.execute("SELECT current_schema() AS name").fetchone()
            if actual["name"] != schema:
                raise EvaluationError(Issue.UNAVAILABLE_SCHEMA)
            yield database
    except psycopg.Error as error:
        if error.sqlstate:
            raise EvaluationError(Issue.SNAPSHOT_READ_FAILED, state=error.sqlstate) from None
        raise EvaluationError(Issue.POSTGRES_UNAVAILABLE) from None
