import hmac
from ipaddress import ip_address

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


OUTCOMES = ("succeeded", "no_result", "rejected", "busy", "unavailable", "failed", "undelivered")
ASR_PROVIDERS = ("aliyun", "qwen3", "funasr")
ASR_OUTCOMES = ("succeeded", "no_speech", "failed")
PROCESSING_BUCKETS_SECONDS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1200)


def bearer_matches(header, token):
    return hmac.compare_digest(header.encode(), f"Bearer {token}".encode())


def may_scrape(peer, authorization, token):
    if token:
        return bearer_matches(authorization, token)
    return ip_address(peer).is_loopback


def request_outcome(status, error_code):
    if status == 200:
        return "succeeded"
    if error_code == "no_speech" or error_code.startswith("voice_sample_"):
        return "no_result"
    if error_code == "model_busy":
        return "busy"
    if status == 503:
        return "unavailable"
    return "failed" if status >= 500 else "rejected"


class InferenceMetrics:
    def __init__(self, operations):
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "recorder_inference_requests_total",
            "Finished inference API requests after authorization, including undelivered responses.",
            ("operation", "outcome"), registry=self.registry,
        )
        self.processing = Histogram(
            "recorder_inference_processing_duration_seconds",
            "Inference processing time after the request body has been received.",
            ("operation",), buckets=PROCESSING_BUCKETS_SECONDS, registry=self.registry,
        )
        self.audio_seconds = Counter(
            "recorder_inference_audio_seconds_total",
            "Total audio duration in seconds processed by each inference operation (for RTF calculation).",
            ("operation",), registry=self.registry,
        )
        self.ready = Gauge(
            "recorder_inference_ready",
            "Whether the inference service models are loaded and ready to serve requests (1=ready, 0=not ready).",
            registry=self.registry,
        )
        self.voiceprint_ready = Gauge(
            "recorder_inference_voiceprint_ready",
            "Whether voiceprint extraction quality guard models are ready (1=ready, 0=degraded).",
            registry=self.registry,
        )
        self.in_flight = Gauge(
            "recorder_inference_in_flight",
            "Number of inference requests currently holding the model execution slot.",
            registry=self.registry,
        )
        self.asr_provider_requests = Counter(
            "recorder_inference_asr_provider_requests_total",
            "ASR decode attempts by provider and outcome.",
            ("provider", "outcome"), registry=self.registry,
        )
        self.asr_fallbacks = Counter(
            "recorder_inference_asr_fallback_total",
            "Count of ASR provider fallbacks (for example cloud ASR falling back to local model).",
            ("from_provider", "to_provider"), registry=self.registry,
        )
        self.ready.set(0)
        self.voiceprint_ready.set(0)
        self.in_flight.set(0)
        for operation in operations:
            self.processing.labels(operation)
            self.audio_seconds.labels(operation)
            for outcome in OUTCOMES:
                self.requests.labels(operation, outcome)
        for provider in ASR_PROVIDERS:
            for outcome in ASR_OUTCOMES:
                self.asr_provider_requests.labels(provider, outcome)
        self.asr_fallbacks.labels("aliyun", "local")

    def set_readiness(self, *, ready: bool, voiceprint_ready: bool):
        self.ready.set(1 if ready else 0)
        self.voiceprint_ready.set(1 if voiceprint_ready else 0)

    def render(self):
        return generate_latest(self.registry)
