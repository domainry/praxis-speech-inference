# AWS Serverless 部署指南

本服务已适配 **AWS Lambda（Container Image + AWS Lambda Web Adapter）**，同时保持与普通 Docker / ECS Fargate 100% 兼容。

## 为什么这套方案能直接跑在 AWS Lambda 上

1. **AWS Lambda Web Adapter**：[Dockerfile.aws-lambda](../../Dockerfile.aws-lambda) 内置官方 `aws-lambda-adapter`，自动将 Lambda Function URL / API Gateway 请求转发到本地 `8000` 端口的 `server.py`。
2. **就绪探针**：`AWS_LWA_READINESS_CHECK_PATH=/healthz` 保证模型加载完成后才开始接收真实业务流量；`/livez` 供存活探针使用。
3. **绕开 AWS 6 MiB 请求体上限**：
   - 短音频（30s 预览、声纹样本，< 6 MiB）：继续直传 `Content-Type: audio/wav`。
   - 长录音（整场转写）：支持发送 `Content-Type: application/json`，Body 为：
     ```json
     {
       "audio_url": "https://<bucket>.s3.<region>.amazonaws.com/<key>?X-Amz-Signature=...",
       "recording_ms": 1800000
     }
     ```
   - 通过 `RECORDER_ALLOWED_AUDIO_URL_HOSTS`（例如 `.s3.amazonaws.com` 或指定 bucket 域名）限制可下载的主机白名单，防止 SSRF。
4. **优雅退出与 OTel 链路**：收到 `SIGTERM` 时等待当前推理请求完成后退出，并在退出前 `flush_tracing()` 避免缩容丢尾包。

## 使用 AWS SAM 部署

```sh
cd deploy/aws
sam build
sam deploy --guided \
  --parameter-overrides \
    InferenceToken="<your-shared-token>" \
    AllowedAudioURLHosts=".s3.amazonaws.com"
```

部署完成后，将输出的 `InferenceEndpointUrl` 配置到 `praxis-assistant` 的 `RECORDER_INFERENCE_URL`，并配置相同的 `RECORDER_INFERENCE_TOKEN`。

## 模型权重存放建议

- **方案 A（推荐，云端 ASR + 轻量本地声纹）**：设置 `DASHSCOPE_API_KEY`，仅将轻量声纹/VAD 模型打入镜像层（总镜像 < 4 GB，冷启动数秒，无需 VPC/EFS）。
- **方案 B（全本地模型）**：将 `data/models` 放到 Amazon EFS，取消 `template.yaml` 中 `FileSystemConfigs` 与 `VpcConfig` 的注释并挂载到 `/mnt/models`。

## Lambda vs ECS Fargate 选型边界

- **选 AWS Lambda**：日常突发流量、低空闲成本、单次推理 < 15 分钟、CPU 推理（或云端 ASR + 本地声纹）。
- **选 ECS Fargate / GPU**：需要本地大模型（如 Qwen3-ASR 1.7B + Nemotron）离线跑 1 小时超长录音，或需要 GPU 加速。直接用根目录 [Dockerfile](../../Dockerfile) 部署即可，无需改业务代码。
