"""Alibaba Cloud DashScope real-time WebSocket ASR provider (paraformer-realtime-v2 / fun-asr-realtime).

Streams 16 kHz mono 16-bit PCM WAV directly over DashScope's WebSocket inference API
with zero external OSS bucket required, returning sentence-level timestamps ready for
local Nemotron-3 speaker diarization and 4-backbone unified-quad voiceprint matching.
"""

import asyncio
import json
import os
import uuid
import wave
from pathlib import Path

DEFAULT_WS_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/inference"
DEFAULT_ALIYUN_MODEL = "paraformer-realtime-v2"
PCM_CHUNK_BYTES = 3200  # 100 ms of 16 kHz 16-bit mono PCM


class AliyunASRError(RuntimeError):
    pass


def configured_aliyun_api_key() -> str:
    for env_name in ("RECORDER_ALIYUN_ASR_API_KEY", "DASHSCOPE_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    secret_file = Path(os.environ.get("RECORDER_ALIYUN_ASR_KEY_FILE", "")) if os.environ.get("RECORDER_ALIYUN_ASR_KEY_FILE") else None
    if secret_file and secret_file.is_file():
        return secret_file.read_text(encoding="utf-8").strip()
    return ""


def configured_aliyun_model() -> str:
    return os.environ.get("RECORDER_ALIYUN_ASR_MODEL", DEFAULT_ALIYUN_MODEL).strip() or DEFAULT_ALIYUN_MODEL


def configured_aliyun_ws_url() -> str:
    return os.environ.get("RECORDER_ALIYUN_ASR_WS_URL", DEFAULT_WS_URL).strip() or DEFAULT_WS_URL


def aliyun_asr_enabled() -> bool:
    provider = os.environ.get("RECORDER_ASR_PROVIDER", "auto").strip().lower()
    if provider == "local":
        return False
    return bool(configured_aliyun_api_key())


async def _stream_pcm_dashscope(pcm_bytes: bytes, duration_ms: int, *, api_key: str, model: str, ws_url: str,
                                language_hints: list[str] | None = None, timeout_s: float = 60.0) -> list[dict]:
    import websockets

    task_id = uuid.uuid4().hex
    headers = {"Authorization": f"bearer {api_key}"}
    params = {
        "format": "pcm",
        "sample_rate": 16000,
        "punctuation_prediction_enabled": True,
        "inverse_text_normalization_enabled": True,
        "disfluency_removal_enabled": False,
    }
    if language_hints:
        params["language_hints"] = language_hints

    run_task = {
        "header": {"action": "run-task", "task_id": task_id, "streaming": "duplex"},
        "payload": {
            "task_group": "audio",
            "task": "asr",
            "function": "recognition",
            "model": model,
            "parameters": params,
            "input": {},
        },
    }
    finish_task = {
        "header": {"action": "finish-task", "task_id": task_id, "streaming": "duplex"},
        "payload": {"input": {}},
    }

    sentences: list[dict] = []
    seen_ids: set[int] = set()

    async with websockets.connect(ws_url, additional_headers=headers, open_timeout=15, close_timeout=10) as ws:
        await ws.send(json.dumps(run_task))

        # Wait for task-started
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=15)
            msg = json.loads(raw)
            event = msg.get("header", {}).get("event", "")
            if event == "task-started":
                break
            if event == "task-failed":
                err_msg = msg.get("header", {}).get("error_message") or "DashScope ASR task failed to start"
                raise AliyunASRError(err_msg)

        async def _sender():
            for offset in range(0, len(pcm_bytes), PCM_CHUNK_BYTES):
                await ws.send(pcm_bytes[offset:offset + PCM_CHUNK_BYTES])
                await asyncio.sleep(0.005)
            await ws.send(json.dumps(finish_task))

        async def _receiver():
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=timeout_s)
                msg = json.loads(raw)
                header = msg.get("header", {})
                event = header.get("event", "")
                if event == "result-generated":
                    sentence = msg.get("payload", {}).get("output", {}).get("sentence")
                    if not isinstance(sentence, dict):
                        continue
                    if not sentence.get("sentence_end"):
                        continue
                    sid = sentence.get("sentence_id")
                    if isinstance(sid, int) and sid in seen_ids:
                        continue
                    if isinstance(sid, int):
                        seen_ids.add(sid)
                    text = str(sentence.get("text", "")).strip()
                    if not text:
                        continue
                    begin_ms = max(0, int(sentence.get("begin_time") or 0))
                    end_ms = int(sentence.get("end_time") or (begin_ms + 1))
                    if duration_ms > 0:
                        begin_ms = min(begin_ms, max(0, duration_ms - 1))
                        end_ms = min(duration_ms, max(begin_ms + 1, end_ms))
                    sentences.append({
                        "start_ms": begin_ms,
                        "end_ms": end_ms,
                        "speaker_local_id": None,
                        "text": text,
                    })
                elif event == "task-finished":
                    break
                elif event == "task-failed":
                    err_msg = header.get("error_message") or "DashScope ASR task failed"
                    raise AliyunASRError(err_msg)

        await asyncio.gather(_sender(), _receiver())

    return sentences


def transcribe_wav_aliyun(wav_path, duration_ms: int, *, api_key: str | None = None,
                          model: str | None = None, ws_url: str | None = None) -> list[dict]:
    """Transcribe a 16 kHz mono PCM WAV file via DashScope WebSocket ASR."""
    key = (api_key if api_key is not None else configured_aliyun_api_key()).strip()
    if not key:
        raise AliyunASRError("未配置阿里云 DashScope API Key。")
    with wave.open(str(wav_path), "rb") as audio:
        if audio.getnchannels() != 1 or audio.getsampwidth() != 2 or audio.getframerate() != 16000:
            raise AliyunASRError("阿里云 ASR 仅支持 16kHz 单声道 16-bit PCM WAV。")
        pcm = audio.readframes(audio.getnframes())
    target_model = model or configured_aliyun_model()
    target_url = ws_url or configured_aliyun_ws_url()
    hints = ["zh", "en"]
    return asyncio.run(
        _stream_pcm_dashscope(
            pcm,
            duration_ms,
            api_key=key,
            model=target_model,
            ws_url=target_url,
            language_hints=hints,
        )
    )
