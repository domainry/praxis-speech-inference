# Praxis Speech Inference

独立的语音 AI 推理服务，为 `praxis-assistant`（及后续其他 Praxis 产品）提供基于 HTTP 的语音计算能力：

- 多语种 ASR 转写（FunASR / Qwen3-ASR / Aliyun Paraformer）
- 说话人分离与重叠语音检测（FunASR / Nemotron Diarization）
- 声纹提取、质量评估与多模型打分匹配

## 目录结构

- 根目录 `*.py`：在线推理服务核心模块（入口 `server.py`）
- `tests/`：在线服务单元测试
- `eval/`：离线评测、阈值校准与样本构建脚本（不打入生产镜像）
- `deploy/`：Docker Compose 编排文件（标准 / Diarization / 私有内网）
- `scripts/run-local.sh`：本地开发启动脚本

## 本地运行

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-monitoring.txt -r requirements-tracing.txt
./scripts/run-local.sh
```

服务默认监听 `http://127.0.0.1:18081`，在 `praxis-assistant` 中通过 `RECORDER_INFERENCE_URL`（以及可选的 `RECORDER_INFERENCE_TOKEN`）接入。

## 运行测试

```sh
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -p "test_*.py"
```

## Docker 部署

```sh
docker compose -f deploy/docker-compose.yml up --build -d
```

如需叠加 Nemotron Diarization 或私有网络 Token 认证：

```sh
docker compose \
  -f deploy/docker-compose.yml \
  -f deploy/docker-compose.diarization.yml \
  -f deploy/docker-compose.private.yml \
  up --build -d
```
