# Monitoring, Tracing & Alerting

## Prometheus Metrics (`GET /metrics`)

- 开发环境默认仅允许 loopback 抓取；生产环境请设置 `RECORDER_INFERENCE_METRICS_TOKEN`，并在 Prometheus 中配置 Bearer Token 抓取。
- 关键指标：
  - `recorder_inference_ready` / `recorder_inference_voiceprint_ready` / `recorder_inference_in_flight`：服务与模型就绪态和并发占用
  - `recorder_inference_requests_total{operation, outcome}`：按操作与结果统计请求量
  - `recorder_inference_processing_duration_seconds{operation}`：核心推理耗时分布
  - `recorder_inference_audio_seconds_total{operation}`：处理音频总时长（秒），用于计算实时率 RTF：
    ```promql
    sum(rate(recorder_inference_processing_duration_seconds_sum{operation="transcribe"}[10m]))
    /
    sum(rate(recorder_inference_audio_seconds_total{operation="transcribe"}[10m]))
    ```
  - `recorder_inference_asr_provider_requests_total{provider, outcome}` / `recorder_inference_asr_fallback_total{from_provider, to_provider}`：云端/本地 ASR 调用与降级监控

## Prometheus 报警规则

将 `deploy/monitoring/prometheus/alerts.yml` 加入 Prometheus `rule_files`，覆盖：
1. 服务掉线 / 模型未就绪（Critical）
2. 声纹质检降级（Warning）
3. 5xx / 不可用失败率 > 5%（Critical）
4. 模型繁忙拒收率 > 10%（Warning）
5. 响应未送达 / 网关超时断开（Warning）
6. 云端 ASR 连续降级到本地模型（Warning）
7. 转写实时率 RTF > 1.0（Warning）

## 可选 OpenTelemetry 分布式 Trace

服务默认解析 `traceparent` 并写入结构化日志中的 `trace_id` / `parent_span_id`。如需向 Tempo / Jaeger 上报推理内部子 Span（`inference.asr`、`inference.diarization`、`inference.voiceprint`）：

```sh
pip install -r requirements-tracing.txt
export OTEL_EXPORTER_OTLP_ENDPOINT="https://otel-collector.internal/v1/traces"
export OTEL_EXPORTER_OTLP_HEADERS="Authorization=Bearer <token>"
```
