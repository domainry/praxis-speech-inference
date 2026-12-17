import hmac
from ipaddress import ip_address

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest


OUTCOMES = ("succeeded", "no_result", "rejected", "busy", "unavailable", "failed", "undelivered")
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
        for operation in operations:
            self.processing.labels(operation)
            for outcome in OUTCOMES:
                self.requests.labels(operation, outcome)

    def render(self):
        return generate_latest(self.registry)
