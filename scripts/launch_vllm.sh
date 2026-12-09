#!/usr/bin/env bash
set -euo pipefail

# Launch Uzhi-OCR-Prism-3.2 1.2B (by KingdomAI / 优智科技) via OpenAI-compatible vLLM server on NVIDIA CUDA (RTX 4090 / A10 / A800 / H100).
#
# Pure OCR usage:
#   UZHI_OCR_MODEL=Uzhi-AI/Uzhi-OCR-Prism-3.2 bash scripts/launch_vllm.sh
#
# Zero-regression Multi-LoRA (OCR + +78 MB Chart LoRA + +78 MB Diagram Mermaid LoRA on ONE 1.2B engine):
#   UZHI_OCR_MODEL=/path/to/Uzhi-OCR-Prism-3.2 \
#   UZHI_OCR_CHART_LORA=/path/to/uzhi-ocr-prism-chart-lora \
#   UZHI_OCR_DIAGRAM_LORA=/path/to/uzhi-ocr-prism-diagram-lora \
#   bash scripts/launch_vllm.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${UZHI_OCR_MODEL:-Uzhi-AI/Uzhi-OCR-Prism-3.2}"
SERVED_NAME="${UZHI_OCR_SERVED_NAME:-${UZHI_OCR_MODEL_NAME:-uzhi-ocr-prism-3.2}}"
PORT="${UZHI_OCR_VLLM_PORT:-8095}"
GPU_UTIL="${UZHI_OCR_GPU_UTIL:-0.85}"
MAX_MODEL_LEN="${UZHI_OCR_MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${UZHI_OCR_MAX_NUM_SEQS:-64}"
CHART_LORA="${UZHI_OCR_CHART_LORA:-}"
DIAGRAM_LORA="${UZHI_OCR_DIAGRAM_LORA:-}"

# Self-contained native Qwen2.5-VL -> Qwen3 decoder bridge (works across vLLM v0.11.x and v0.12+)
python3 "${SCRIPT_DIR}/patch_teleocr_vllm.py"

LORA_ARGS=()
LORA_MODULES=()
if [ -n "${CHART_LORA}" ]; then
  LORA_MODULES+=("chart=${CHART_LORA}")
fi
if [ -n "${DIAGRAM_LORA}" ]; then
  LORA_MODULES+=("diagram=${DIAGRAM_LORA}")
fi
if [ "${#LORA_MODULES[@]}" -gt 0 ]; then
  LORA_ARGS+=(--enable-lora --max-loras 4 --max-lora-rank 128 --lora-modules "${LORA_MODULES[@]}")
fi

exec python3 -m vllm.entrypoints.openai.api_server \
  --model "${MODEL}" \
  --served-model-name "${SERVED_NAME}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --enable-prefix-caching \
  --trust-remote-code \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  "${LORA_ARGS[@]}"
