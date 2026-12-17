"""Optional OpenTelemetry tracing for praxis-speech-inference.

Activates only when OTEL_EXPORTER_OTLP_ENDPOINT is configured and the optional
OpenTelemetry packages (requirements-tracing.txt) are installed. Otherwise all
span helpers are zero-overhead no-ops.
"""

from contextlib import contextmanager
import os


_TRACER = None
_PROVIDER = None
_PROPAGATOR = None
_SPAN_KIND_SERVER = None
_SPAN_KIND_INTERNAL = None
_STATUS_ERROR = None


def init_tracing(service_name: str = "praxis-speech-inference") -> bool:
    global _TRACER, _PROVIDER, _PROPAGATOR, _SPAN_KIND_SERVER, _SPAN_KIND_INTERNAL, _STATUS_ERROR
    if _TRACER is not None:
        return True
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if not endpoint:
        return False
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.trace import SpanKind, StatusCode
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
    except ImportError:
        return False

    resource = Resource.create({
        "service.name": os.environ.get("OTEL_SERVICE_NAME", service_name).strip() or service_name,
    })
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    _PROVIDER = provider
    _TRACER = trace.get_tracer("praxis.speech.inference")
    _PROPAGATOR = TraceContextTextMapPropagator()
    _SPAN_KIND_SERVER = SpanKind.SERVER
    _SPAN_KIND_INTERNAL = SpanKind.INTERNAL
    _STATUS_ERROR = StatusCode.ERROR
    return True


def flush_tracing(timeout_ms: int = 5000) -> None:
    if _PROVIDER is not None:
        try:
            _PROVIDER.force_flush(timeout_millis=timeout_ms)
        except Exception:
            pass


@contextmanager
def start_server_span(name: str, headers, attributes: dict | None = None):
    if _TRACER is None:
        yield None
        return
    carrier = {}
    if headers is not None:
        for key in ("traceparent", "tracestate"):
            value = headers.get(key)
            if value:
                carrier[key] = value
    parent_ctx = _PROPAGATOR.extract(carrier=carrier) if _PROPAGATOR is not None else None
    with _TRACER.start_as_current_span(name, context=parent_ctx, kind=_SPAN_KIND_SERVER) as span:
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    span.set_attribute(k, v)
        yield span


@contextmanager
def start_stage_span(name: str, attributes: dict | None = None):
    if _TRACER is None:
        yield None
        return
    with _TRACER.start_as_current_span(name, kind=_SPAN_KIND_INTERNAL) as span:
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    span.set_attribute(k, v)
        yield span


def mark_span_error(span, error_code: str, status_code: int | None = None):
    if span is None or _STATUS_ERROR is None:
        return
    if status_code is not None:
        span.set_attribute("http.status_code", status_code)
    if error_code:
        span.set_attribute("error.code", error_code)
    span.set_status(_STATUS_ERROR, error_code or "error")
