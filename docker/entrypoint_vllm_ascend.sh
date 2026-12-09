#!/usr/bin/env bash
set -euo pipefail

MODEL="${UZHI_OCR_MODEL:-/models/Uzhi-OCR-Prism-3.2}"
SERVED_NAME="${UZHI_OCR_MODEL_NAME:-uzhi-ocr-prism-3.2}"
PORT="${UZHI_OCR_VLLM_PORT:-8095}"
MAX_MODEL_LEN="${UZHI_OCR_MAX_MODEL_LEN:-16384}"
MAX_NUM_SEQS="${UZHI_OCR_MAX_NUM_SEQS:-64}"
NPU_UTIL="${UZHI_OCR_NPU_UTIL:-0.85}"
ENFORCE_EAGER="${UZHI_OCR_ENFORCE_EAGER:-1}"

export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

set +u
[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ] && source /usr/local/Ascend/ascend-toolkit/set_env.sh
[ -f /usr/local/Ascend/nnal/atb/set_env.sh ] && source /usr/local/Ascend/nnal/atb/set_env.sh
set -u

LORA_ARGS=()
LORA_MODULES=()
if [ -n "${UZHI_OCR_CHART_LORA:-}" ]; then
  LORA_MODULES+=("chart=${UZHI_OCR_CHART_LORA}")
fi
if [ -n "${UZHI_OCR_DIAGRAM_LORA:-}" ]; then
  LORA_MODULES+=("diagram=${UZHI_OCR_DIAGRAM_LORA}")
fi
if [ "${#LORA_MODULES[@]}" -gt 0 ]; then
  LORA_ARGS+=(--enable-lora --max-loras 4 --max-lora-rank 128 --lora-modules "${LORA_MODULES[@]}")
  ENFORCE_EAGER=1
fi

EAGER_ARGS=()
if [ "${ENFORCE_EAGER}" = "1" ]; then
  EAGER_ARGS+=(--enforce-eager)
fi

exec vllm serve "${MODEL}" \
  --served-model-name "${SERVED_NAME}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --gpu-memory-utilization "${NPU_UTIL}" \
  --enable-prefix-caching \
  --trust-remote-code \
  --limit-mm-per-prompt '{"image":1}' \
  "${EAGER_ARGS[@]}" \
  "${LORA_ARGS[@]}" \
  "$@"
