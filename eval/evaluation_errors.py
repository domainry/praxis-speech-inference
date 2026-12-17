"""Stable error codes and English diagnostics for recording evaluation."""

from enum import Enum, unique


@unique
class Issue(Enum):
    # Corpus and run manifests
    INVALID_MANIFEST = "Invalid manifest fields or version."
    MISSING_CORPUS_SOURCE = "A public diagnostic corpus needs a name, revision and HTTPS source URL."
    EMPTY_CORPUS = "The corpus has no cases."
    INVALID_CASE = "Case {case}: invalid fields or ID."
    DUPLICATE_OR_INVALID_CASE = "Case {case}: invalid or duplicate ID or audio digest."
    INVALID_DURATION_OR_DISTANCE = "Case {case}: invalid duration or distance."
    MISSING_ENVIRONMENT = "Case {case}: specify the recording environment and device."
    INVALID_RECORDING_DATE = "Case {case}: invalid recording date."
    INVALID_SCENARIOS = "Case {case}: invalid or duplicate scenario tags."
    INVALID_PUBLIC_SPEAKERS = "Case {case}: invalid public speaker IDs."
    INVALID_PARTICIPANTS = "Case {case}: invalid participant or consent IDs."
    INVALID_ANNOTATIONS = "Case {case}: invalid annotations."
    INVALID_SEGMENT = "Case {case}: invalid annotation interval, text or speaker."
    DUPLICATE_SEGMENT = "Case {case}: repeated annotation for the same speaker and interval."
    INCOMPLETE_RUN = "The run must cover every case in the corpus exactly once."
    INVALID_RECORDING_BINDING = "Invalid recording ID or upload start time."
    INVALID_ENROLLMENT_SOURCE = "Invalid enrollment source recording ID."
    INVALID_CAPTURE_SOURCE = "Invalid long-session source recording ID."
    REUSED_RECORDING = "A Recorder recording cannot represent multiple cases."
    INVALID_ENROLLMENT_TRIAL = (
        "Invalid or duplicate enrollment trial. Check the speaker, contact and confirmation segment."
    )
    INVALID_VOICE_PROFILE = "Invalid voice profile ID or enrolled contact mapping."

    # Recording and capture evidence
    NOT_REGULAR_FILE = "Audio evidence must be a regular file."
    INVALID_AUDIO_METADATA = "Case {case}: invalid recording source, storage key or duration."
    UNSAFE_AUDIO_DIRECTORY = "Case {case}: the audio directory is unsafe or marked as deleted."
    WAV_DIGEST_MISMATCH = "Case {case}: normalized WAV size or SHA-256 mismatch."
    INVALID_WAV_FORMAT = "Case {case}: expected mono 16 kHz 16-bit PCM WAV."
    WAV_DURATION_MISMATCH = "Case {case}: WAV frame count does not match the duration."
    ORIGINAL_DIGEST_MISMATCH = "Case {case}: uploaded file size or SHA-256 mismatch."
    CAPTURE_DIGEST_MISMATCH = "Case {case}: captured audio does not match the normalized WAV."
    RECEIPT_TOO_LARGE = "Case {case}: audio receipt exceeds the size limit."
    AUDIO_READ_FAILED = "Case {case}: cannot read the normalized WAV, original upload or receipt."
    RECEIPT_MISMATCH = "Case {case}: audio receipt does not match the recording."
    INVALID_FIRST_CHUNK_TIME = "Case {case}: first chunk time does not match the receipt."
    MISSING_COMPLETION_RECEIPT = "Case {case}: missing completion receipt."
    UPLOAD_SIZE_MISMATCH = "Case {case}: upload receipt has a different byte count."
    INVALID_CAPTURE_TIMELINE = "Case {case}: inconsistent capture duration, timestamps or timeline."
    INVALID_CAPTURE_GAP = "Case {case}: invalid capture gap."
    MISSING_RECORDING = "Case {case}: no saved recording found."
    MIXED_OWNERS = "All recordings in one run must belong to the same tenant and account."
    INVALID_AUDIO_DIGEST = "Case {case}: invalid audio digest or duration."
    MANIFEST_AUDIO_MISMATCH = "Case {case}: manifest digest or duration differs from the saved recording."
    MISSING_RECORDING_DATE = "Case {case}: Recorder has no capture timestamp. Supply the actual recording date."
    LATE_UPLOAD_START = "Case {case}: upload started after the recording was saved."
    INCOMPLETE_ANALYSIS = "Case {case}: analysis has not finished or the recording is missing."
    RECORDING_MISMATCH = "Case {case}: audio digest or duration mismatch."
    MISSING_WAV_DIGEST = "Case {case}: missing normalized WAV digest."
    MISSING_ANALYSIS_RECEIPT = "Case {case}: missing analysis completion receipt."
    MISSING_FIRST_CHUNK = "Case {case}: missing server receipt for the first chunk. Upload the original audio again."
    TRANSCRIPT_STATUS_MISMATCH = "Case {case}: transcript and recording status disagree."
    INVALID_MODEL_TRANSCRIPT = "Case {case}: invalid original model transcript."
    MISSING_MICROPHONE_SOURCE = "Case {case}: the long session has no saved microphone capture."
    CAPTURE_OWNER_MISMATCH = "The capture must belong to the same tenant and account as the recording."
    CAPTURE_AUDIO_MISMATCH = "Case {case}: the original capture has a different digest or duration."
    MISSING_CAPTURE_DATE = "Case {case}: missing original capture date."
    DUPLICATE_WAV = "Cases {case} and {other} use the same normalized WAV. Score each recording only once."
    CONFLICTING_WINDOWS = "Conflicting analysis window receipts. Transcribe again before evaluating."
    INVALID_WINDOWS = "Invalid analysis window intervals. Transcribe again before evaluating."

    # Voice decisions and enrollment
    DUPLICATE_MATCH_JOB = "Multiple jobs claim the same voice match. Run the evaluation again."
    MISSING_PROFILE_PARAMETERS = "Missing active speaker model revision or thresholds."
    INVALID_CALIBRATION_REPORT = "Acceptance requires a passing calibration report."
    INVALID_CALIBRATION_COUNTS = "Incomplete, inconsistent or failing calibration counts by device and distance."
    CALIBRATION_PROFILE_MISMATCH = "The calibration ID or profile differs from the run manifest."
    MISSING_CALIBRATION_GALLERY = "Missing enrollment gallery digest in the calibration report."
    INVALID_CALIBRATION_DIGESTS = "Missing or invalid {split} WAV digests in the calibration report."
    OVERLAPPING_CALIBRATION_SPLITS = "Calibration and validation must use different normalized WAVs."
    PENDING_VOICE_MATCH = "Wait for queued voice matches to finish before retrying."
    DUPLICATE_VOICE_MATCH = "Multiple voice matches for the same speaker."
    PROFILE_MISMATCH = "Recording profile differs from the run manifest."
    MIXED_RECORDING_PROFILES = "The recording contains different speaker model revisions or thresholds."
    MISSING_GALLERY_RECEIPT = "Missing gallery completion receipt. Evaluate a fresh recording."
    UNSTABLE_GALLERY = "The gallery changed during matching or has an invalid receipt. Retry with a fixed gallery."
    ENROLLMENT_OWNER_MISMATCH = "The enrollment source must belong to the same tenant and account."
    ENROLLMENT_AUDIO_MISMATCH = (
        "Case {case}: the enrollment source and evaluated recording have different normalized WAVs."
    )
    INVALID_GALLERY_ID = "Invalid enrollment, embedding or contact ID in the gallery."
    INVALID_GALLERY = "The voice gallery is empty or contains duplicate enrollments."
    INVALID_GALLERY_SOURCE = "Invalid source digest or interval in the voice gallery."
    ENROLLMENT_GALLERY_MISMATCH = "The matched gallery differs from the active enrollments in the manifest."
    MISSING_ENROLLMENT_INTERVAL = "The enrolled sample has no valid source interval."
    MATCH_SELECTION_MISMATCH = (
        "The selected voice sample or interval differs from the completion receipt. Evaluate a fresh "
        "recording."
    )
    INVALID_CONFIRMATION = "The confirmation does not belong to this recording or has an invalid interval."
    MISSING_CONTACT_LABEL = "No contact label for the enrollment confirmation."
    CONFIRMATION_TIME_MISMATCH = "Enrollment confirmation times differ from the recording."
    PENDING_ENROLLMENT = "Wait for enrollment to finish before retrying."
    MISSING_ENROLLMENT_RECEIPT = "No completion receipt matches the confirmation segment."
    INVALID_ENROLLMENT_INTERVAL = "The selected interval is invalid or belongs to another enrollment job."

    # Acceptance thresholds and paired devices
    MISSING_SCORE_LIMITS = "Acceptance requires calibrated score limits."
    MISSING_IDENTITY_COUNTS = "Case {case}: missing recording conditions or identity counts."
    INVALID_PICKUP_CONDITION = "Case {case}: invalid device or distance."
    INVALID_CANDIDATE_COUNT = "Case {case}: invalid unmapped candidate count."
    INVALID_PROBE_DECISIONS = "Case {case}: invalid per-segment identity decisions."
    INVALID_IDENTITY_ROSTER = "Case {case}: missing or invalid speaker roster."
    UNLISTED_SPEAKER = "Case {case}: a decision refers to an unlisted speaker."
    INCONSISTENT_IDENTITY_COUNTS = "Case {case}: inconsistent identity counts."
    PROBE_COUNTS_MISMATCH = "Case {case}: totals disagree with per-segment decisions."
    OVERALL_LIMITS_FAILED = "Overall identity results do not meet the calibrated limits."
    INSUFFICIENT_TRIALS = "{device} at {distance}: {actual} independent {group} trials, minimum {minimum}."
    CONDITION_LIMITS_FAILED = "{device} at {distance}: identity results do not meet the calibrated limits."
    MISSING_REFERENCE_TURNS = "Case {case}: no reference turns to compare."
    INVALID_REFERENCE_TURNS = "Case {case}: reference text cannot be split by turn."
    INVALID_DEVICE_PAIRS = "Device pair manifest is empty or invalid."
    INVALID_DEVICE_PAIR = "Invalid device pair entry."
    DUPLICATE_OR_UNKNOWN_PAIR = "Pair {pair}: duplicate pair ID, repeated case or unknown case."
    IDENTICAL_DEVICE_PAIR = "Pair {pair}: device and distance are identical."
    INCONSISTENT_DEVICE_PAIR = (
        "Pair {pair}: environment, date, participants, reference turns or relative times differ."
    )
    INCOMPLETE_DEVICE_PAIRS = "Device pairs must cover every recording."
    TURN_EDIT_MISMATCH = "Turn edit counts do not sum to the recording's character error count."

    # Evaluation mode and corpus coverage
    DIAGNOSTIC_ACCEPTANCE = "Public diagnostics cannot serve as an acceptance baseline."
    UNEXPECTED_CALIBRATION_REPORT = "--calibration-report requires --acceptance."
    DIAGNOSTIC_AUDIO_REQUIRED = "Public enrollment trials require --verify-audio."
    UNEXPECTED_ENROLLMENT_SOURCE = "An enrollment source requires --acceptance."
    UNEXPECTED_CAPTURE_SOURCE = "capture_source_id requires --acceptance and a 30-60 minute recording."
    MISSING_VOICE_PROFILE = "Acceptance requires a voice profile and enrolled contact mapping."
    MISSING_SCENARIOS = "Missing acceptance evidence for {scenarios}."
    MISSING_ENROLLMENT_SOURCE = "Specify the earlier enrollment recording for acceptance."
    MISSING_CALIBRATION_REPORT = "Provide a calibration report with --calibration-report."
    REUSED_CALIBRATION_AUDIO = "Case {case}: this WAV was used for calibration. Choose an independent recording."
    REUSED_VALIDATION_AUDIO = "Case {case}: this WAV was used for validation. Choose an independent recording."
    NO_ACTIVE_ENROLLMENTS = "Case {case}: the enrollment source has no authorized samples."
    UNMAPPED_ENROLLMENT = "Case {case}: the gallery contains an unmapped contact."
    MIXED_RUN_PROFILES = "Recordings use different speaker model revisions or thresholds."
    ACTIVE_PROFILE_MISMATCH = "Case {case}: active model or thresholds differ from calibration."
    MIXED_GALLERIES = "Acceptance requires the same fixed gallery for every match."
    CALIBRATION_GALLERY_MISMATCH = "Case {case}: the matched gallery differs from calibration."
    MISSING_CONTINUOUS_CAPTURE = (
        "Provide a 30-60 minute recording with at least 30 continuous minutes. Link the original microphone "
        "capture for re-uploads."
    )
    NO_PROFILED_DECISIONS = "No calibrated decisions match the annotations. Unresolved counts by reason: {reasons}"
    MISSING_IDENTITY_GROUP = (
        "Both enrolled and unknown speakers need calibrated decisions. Unresolved counts by reason: {reasons}"
    )
    INSUFFICIENT_CROSS_DAY_SPEAKERS = (
        "Verified {actual} of {minimum} required speakers across days. Check the enrollment receipts and "
        "single-speaker segments."
    )
    MISSING_LONG_GAP_PAIR = (
        "Two decisions for one enrolled speaker must span a window boundary with no speech from that speaker "
        "in the overlap."
    )
    NO_VERIFIED_LONG_GAP_MATCH = (
        "Both decisions for one enrolled speaker must be correct in the same verified long recording."
    )
    INVALID_BASELINE_METRIC = "Invalid metric in the baseline."
    PAIR_ANALYSIS_FAILED = "Case {case}: analysis failed. Fix the failure before comparing devices."
    PAIR_MODEL_MISMATCH = "Paired devices used different transcription models or settings."
    PAIR_GALLERY_MISMATCH = "Paired devices used different voice galleries."
    PAIR_ENROLLMENT_MISMATCH = "Paired devices used different enrollment model versions."

    # Baseline comparison
    BASELINE_METRICS_MISMATCH = "The baseline and current run report different metrics."
    INVALID_UNRESOLVED_COUNTS = "Invalid unresolved identity counts in the baseline."
    BASELINE_GROUPS_MISMATCH = "The baseline and current run have different scenario, distance or device groups."
    INVALID_TRIAL_CONFIRMATION = "Case {case}: invalid enrollment confirmation interval."
    BASELINE_ENROLLMENT_MISMATCH = "The baseline lacks selection receipts for the earlier cross-day enrollments."
    BASELINE_SELECTION_MISMATCH = "Baseline selection quality metrics differ from the enrollment trials."
    INVALID_IDENTITY_DETAILS = "Case {case}: invalid probe intervals or inconsistent identity counts."
    IDENTITY_SCOPE_MISMATCH = "Case {case}: identity coverage differs from the baseline."
    MISSING_CALIBRATED_CONDITIONS = "Baseline lacks verified device and distance combinations."
    BASELINE_CORPUS_MISMATCH = "Use the same report version and corpus manifest as the baseline."
    BASELINE_SCOPE_MISMATCH = "Use the same evaluation mode as the baseline."
    BASELINE_COVERAGE_MISMATCH = "Acceptance requires the same verified coverage as the baseline."
    BASELINE_CAPTURE_MISMATCH = "Acceptance requires the same long-session capture receipts as the baseline."
    MISSING_BASELINE_CALIBRATION = "Baseline lacks verified calibration evidence."
    BASELINE_ENROLLMENT_CASES_MISMATCH = "Use the same enrollment cases as the baseline."
    BASELINE_GALLERY_MISMATCH = "Baseline gallery differs from its calibration report."
    BASELINE_SOURCES_MISMATCH = "Use the same contacts, normalized WAV files and enrollment intervals as the baseline."
    MISSING_BASELINE_CROSS_DAY = "Baseline lacks cross-day identity evidence."
    MISSING_BASELINE_AUDIO = "Baseline lacks verified audio files and save receipts."
    MISSING_BASELINE_UPLOAD_TIME = "Baseline lacks server timestamps for the first uploaded chunks."
    MISSING_BASELINE_SELECTIONS = "Baseline lacks verified match intervals and completion receipts."
    INVALID_BASELINE_LONG_GAP = "Baseline lacks valid cross-window evidence with two correct decisions."
    BASELINE_LONG_GAP_MISMATCH = (
        "Baseline capture evidence and both correct decisions must belong to the same long recording."
    )
    BASELINE_CONTACTS_MISMATCH = "Use the same enrolled speaker IDs and contact mapping as the baseline."
    BASELINE_CASES_MISMATCH = "The run and baseline have different cases."
    BASELINE_ROSTER_MISMATCH = "Use the same speakers and identity groups as the baseline."
    BASELINE_CONDITIONS_MISMATCH = "Use the same devices and distances as the baseline."
    INVALID_BASELINE_BINDINGS = "Baseline needs a distinct recording digest for each case."
    REUSED_BASELINE_RECORDING = (
        "Case {case}: recording reused from the baseline. Re-upload and analyze the same audio before "
        "comparing."
    )
    BASELINE_WAV_MISMATCH = (
        "Case {case}: normalized WAV digest missing or different from the baseline. Check transcoding."
    )
    BASELINE_TRIAL_MISMATCH = "Case {case}: enrollment speaker or confirmation interval differs from the baseline."
    MISSING_BASELINE_PROFILE = "Baseline lacks active speaker model and thresholds."
    MISSING_QUALITY_VERSION = "A report is missing the voice selection quality version."
    BASELINE_EMBEDDINGS_MISMATCH = "Use the same embeddings for the same model and quality version."
    BASELINE_MATCH_GALLERY_MISMATCH = (
        "Case {case}: different match gallery or missing baseline receipt. Retry with a fixed gallery."
    )
    BASELINE_DEVICES_MISMATCH = "Device groups differ from the baseline."
    MISSING_BASELINE_FIELDS = "Baseline lacks fields required by this evaluator."

    # Conditions, recording dates and PostgreSQL evidence
    UNCALIBRATED_CONDITION = "{device} at {distance} requires passing calibration and independent validation."
    MISSING_PICKUP_DISTANCE = "{device} needs recordings at both 1 m and 3 m. Missing {missing}."
    INVALID_TIME_ZONE = "Specify an IANA time zone such as Asia/Shanghai."
    INVALID_CAPTURE_TIMESTAMP = "Case {case}: invalid Recorder timestamp."
    RECORDING_DATE_MISMATCH = "Case {case}: recording date differs from the Recorder date of {day} in {zone}."
    MISSING_POSTGRES_DRIVER = "Install scripts/requirements-postgres-storage.txt first."
    UNREADABLE_DSN = "Cannot read the Recorder PostgreSQL connection file."
    EMPTY_DSN = "The Recorder PostgreSQL connection file is empty."
    UNAVAILABLE_SCHEMA = "The requested Recorder PostgreSQL schema is missing or inaccessible."
    SNAPSHOT_READ_FAILED = "Cannot read the Recorder snapshot (SQLSTATE {state})."
    POSTGRES_UNAVAILABLE = "Cannot connect to Recorder PostgreSQL. Check the database and connection file."


class EvaluationError(ValueError):
    """Callers can inspect code and context without parsing the diagnostic."""

    def __init__(self, issue: Issue, **context):
        self.code = issue.name.lower()
        self.context = context
        super().__init__(f"[{self.code}] " + issue.value.format(**context))
