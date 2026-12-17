FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 RECORDER_INFERENCE_ADDR=0.0.0.0 RECORDER_MODEL_DIR=/models

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt
RUN groupadd --gid 10001 recorder && useradd --uid 10001 --gid recorder --create-home recorder

COPY requirements-monitoring.txt requirements-tracing.txt ./
RUN pip install --no-cache-dir -r requirements-monitoring.txt -r requirements-tracing.txt

COPY aliyun_asr.py inference_metrics.py models.py multilingual.py qwen3_asr_engine.py server.py sentence_turns.py speakers.py speaker_overlap.py speech_confirmation.py speaker_tracks.py native_diarization.py native_voice_worker.py tracing.py voiceprint.py voice_match.py voice_scoring.py ./
USER recorder
RUN python -c "import server, native_voice_worker"
EXPOSE 8000
CMD ["python", "server.py", "serve"]
