# Kubernetes 部署指南

## 前置准备

1. **构建并推送镜像**（使用根目录 [Dockerfile](../../Dockerfile)）：
   ```sh
   docker build -t ghcr.io/domainry/praxis-speech-inference:latest .
   docker push ghcr.io/domainry/praxis-speech-inference:latest
   ```
2. **准备模型存储 PVC**（`praxis-speech-models`，包含模型权重，建议 `ReadOnlyMany` 或 `ReadWriteMany`）。
3. **创建 Secret**（参考 [secret.example.yaml](secret.example.yaml)）：
   ```sh
   kubectl create secret generic praxis-speech-inference-secrets \
     --from-literal=inference_token="<shared-token>" \
     --from-literal=metrics_token="<prometheus-token>" \
     --from-literal=dashscope_api_key="<optional-dashscope-key>"
   ```

## 部署服务

```sh
kubectl apply -k deploy/k8s
kubectl rollout status deployment/praxis-speech-inference
```

## 与 `praxis-assistant` 联调

在 `praxis-assistant` 的 Deployment 环境变量中配置集群内网地址与同一共享 Token：

```yaml
- name: RECORDER_INFERENCE_URL
  value: "http://praxis-speech-inference:8000"
- name: RECORDER_INFERENCE_TOKEN
  valueFrom:
    secretKeyRef:
      name: praxis-speech-inference-secrets
      key: inference_token
```

## 关键设计说明

- **三探针分离**：`startupProbe` 和 `readinessProbe` 探 `/healthz`（等模型加载完成再接流量，最长容忍 5 分钟冷启动），`livenessProbe` 探 `/livez`（不会因为长音频推理占用模型锁而误杀 Pod）。
- **零中断滚动发布**：`maxUnavailable: 0` + `terminationGracePeriodSeconds: 180` + 服务端 `SIGTERM` 优雅退出，发布时先拉起新 Pod 并预热就绪，再等旧 Pod 完成在途推理后退出。
- **监控与告警**：Prometheus 可直接抓取 `:8000/metrics`（配置 Bearer `metrics_token`），告警规则见 [deploy/monitoring/prometheus/alerts.yml](../monitoring/prometheus/alerts.yml)。
