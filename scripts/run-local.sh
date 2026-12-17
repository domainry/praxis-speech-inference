#!/usr/bin/env bash
set -euo pipefail

service_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$service_root"

export RECORDER_INFERENCE_ADDR="${RECORDER_INFERENCE_ADDR:-127.0.0.1}"
export RECORDER_INFERENCE_PORT="${RECORDER_INFERENCE_PORT:-${INFERENCE_PORT:-18081}}"

if ( : </dev/tcp/"$RECORDER_INFERENCE_ADDR"/"$RECORDER_INFERENCE_PORT" ) 2>/dev/null; then
  printf '推理服务已在 %s:%s 运行，复用现有实例。\n' "$RECORDER_INFERENCE_ADDR" "$RECORDER_INFERENCE_PORT" >&2
  exit 0
fi

# Resolve data/model root: explicit env > local data dir > sibling praxis-assistant/praxis-recorder data dir
default_data_dir="$service_root/data"
if [[ ! -d "$default_data_dir/models" ]]; then
  for sibling in "$service_root/../praxis-assistant/data" "$service_root/../praxis-recorder/data"; do
    if [[ -d "$sibling/models" ]]; then
      default_data_dir="$sibling"
      break
    fi
  done
fi
export RECORDER_MODEL_DIR="${RECORDER_MODEL_DIR:-$default_data_dir/models}"

native="$RECORDER_MODEL_DIR/quiet-native"
binary="$native/bin/nemo-speech"
weights="$native/Nemotron-3-Diarization.q8_0.gguf"
if [[ -z "${RECORDER_DIARIZATION_BINARY:-}" && -z "${RECORDER_DIARIZATION_MODEL_FILE:-}" ]]; then
  if [[ -x "$binary" && -f "$weights" ]]; then
    export RECORDER_DIARIZATION_BINARY="$binary" RECORDER_DIARIZATION_MODEL_FILE="$weights"
    export RECORDER_DIARIZATION_MODE="${RECORDER_DIARIZATION_MODE:-window}"
    export RECORDER_VOICE_NATIVE_GUARD="${RECORDER_VOICE_NATIVE_GUARD:-true}"
  else
    printf '未找到完整的本机 Nemotron 程序和权重，默认使用 FunASR。\n' >&2
  fi
fi

export RECORDER_ASR_MODEL="${RECORDER_ASR_MODEL:-qwen3-asr-1.7b}"
export RECORDER_SPEAKER_MODEL="${RECORDER_SPEAKER_MODEL:-unified-quad}"

# Align RECORDER_VOICE_COHORT -> RECORDER_VOICE_COHORT_FILE if legacy variable was supplied
if [[ -z "${RECORDER_VOICE_COHORT_FILE:-}" && -n "${RECORDER_VOICE_COHORT:-}" ]]; then
  export RECORDER_VOICE_COHORT_FILE="$RECORDER_VOICE_COHORT"
fi

if [[ -z "${RECORDER_VOICE_COHORT_FILE+x}" || -z "${RECORDER_VOICE_COHORT_FILE:-}" ]]; then
  speaker_model="$RECORDER_SPEAKER_MODEL"
  if [[ "$speaker_model" == "resnet293-lm" ]]; then
    resnet_cohort="$default_data_dir/verification/multilingual-public/cohort-resnet293-multilingual-noisy.npz"
    if [[ -f "$resnet_cohort" ]]; then
      export RECORDER_VOICE_COHORT_FILE="$resnet_cohort"
    fi
  else
    multilingual_cohort="$default_data_dir/verification/multilingual-public/cohort-${speaker_model}-multilingual.npz"
    default_cohort="$default_data_dir/verification/cross-day-smiip/cohort-${speaker_model}.npz"
    if [[ -f "$multilingual_cohort" ]]; then
      export RECORDER_VOICE_COHORT_FILE="$multilingual_cohort"
    elif [[ -f "$default_cohort" ]]; then
      export RECORDER_VOICE_COHORT_FILE="$default_cohort"
    fi
  fi
fi

if [[ -z "${DASHSCOPE_API_KEY:-}" && -z "${RECORDER_ALIYUN_ASR_API_KEY:-}" && -f "$default_data_dir/secrets/aliyun_dashscope_key" ]]; then
  export DASHSCOPE_API_KEY="$(tr -d '\r\n' < "$default_data_dir/secrets/aliyun_dashscope_key")"
fi

python_bin="${PYTHON_BIN:-}"
if [[ -z "$python_bin" ]]; then
  if [[ -x "$service_root/.venv/bin/python" ]]; then
    python_bin="$service_root/.venv/bin/python"
  else
    python_bin="python3"
  fi
fi

asr_display="${RECORDER_ASR_MODEL:-qwen3-asr-1.7b}"
if [[ -n "${DASHSCOPE_API_KEY:-}${RECORDER_ALIYUN_ASR_API_KEY:-}" && "${RECORDER_ASR_PROVIDER:-auto}" != "local" ]]; then
  asr_display="aliyun:${RECORDER_ALIYUN_ASR_MODEL:-paraformer-realtime-v2} (fallback:${RECORDER_ASR_MODEL:-qwen3-asr-1.7b})"
fi

printf '▶ Praxis Speech Inference listening on http://%s:%s (asr=%s diarizer=%s speaker=%s cohort=%s)\n' \
  "$RECORDER_INFERENCE_ADDR" "$RECORDER_INFERENCE_PORT" \
  "$asr_display" \
  "${RECORDER_DIARIZATION_MODE:-window}" \
  "${RECORDER_SPEAKER_MODEL:-unified-quad}" \
  "${RECORDER_VOICE_COHORT_FILE:-none}" >&2

exec "$python_bin" "$service_root/server.py" serve
