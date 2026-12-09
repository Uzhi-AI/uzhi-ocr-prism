#!/usr/bin/env bash
set -euo pipefail

# Launch Uzhi-OCR-Prism-3.2 1.2B (by KingdomAI / 优智科技) on Huawei Ascend NPU via official `vllm-ascend:v0.23.0+` (ZERO weight conversion!).
# Shares the EXACT SAME safetensors base weights & +78 MB PEFT adapters as NVIDIA CUDA.
#
# Execution mode note (Huawei Ascend):
#   - Pure single-1.2B OCR (no LoRA): ACLGraph is ENABLED by default (ENFORCE_EAGER=0) -> ~5x faster throughput.
#   - Multi-LoRA (`UZHI_OCR_CHART_LORA` / `UZHI_OCR_DIAGRAM_LORA`): automatically enables `--enforce-eager`
#     to avoid CANN EE1016 stream-sync inside `punica_npu` ACLGraph capture (~45s cold start).
#
# Usage:
#   UZHI_OCR_MODEL=/path/to/Uzhi-OCR-Prism-3.2 ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/launch_vllm_ascend.sh
#
# Multi-LoRA usage:
#   UZHI_OCR_MODEL=/path/to/Uzhi-OCR-Prism-3.2 \
#   UZHI_OCR_CHART_LORA=/path/to/uzhi-ocr-prism-chart-lora \
#   UZHI_OCR_DIAGRAM_LORA=/path/to/uzhi-ocr-prism-diagram-lora \
#   ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/launch_vllm_ascend.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${UZHI_OCR_MODEL:-Uzhi-AI/Uzhi-OCR-Prism-3.2}"
SERVED_NAME="${UZHI_OCR_SERVED_NAME:-${UZHI_OCR_MODEL_NAME:-uzhi-ocr-prism-3.2}}"
PORT="${UZHI_OCR_VLLM_PORT:-8095}"
NPU_UTIL="${UZHI_OCR_NPU_UTIL:-0.85}"
MAX_MODEL_LEN="${UZHI_OCR_MAX_MODEL_LEN:-16384}"
MAX_NUM_SEQS="${UZHI_OCR_MAX_NUM_SEQS:-64}"
CHART_LORA="${UZHI_OCR_CHART_LORA:-}"
DIAGRAM_LORA="${UZHI_OCR_DIAGRAM_LORA:-}"

export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

set +u
[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ] && source /usr/local/Ascend/ascend-toolkit/set_env.sh
[ -f /usr/local/Ascend/nnal/atb/set_env.sh ] && source /usr/local/Ascend/nnal/atb/set_env.sh
set -u

# Self-contained native Qwen2.5-VL -> Qwen3 decoder bridge (preserves Ascend VisionAttention, ACLGraph & punica_npu)
python3 "${SCRIPT_DIR}/patch_teleocr_vllm.py"

LORA_ARGS=()
LORA_MODULES=()
if [ -n "${CHART_LORA}" ]; then
  LORA_MODULES+=("chart=${CHART_LORA}")
fi
if [ -n "${DIAGRAM_LORA}" ]; then
  LORA_MODULES+=("diagram=${DIAGRAM_LORA}")
fi

DEFAULT_EAGER=0
if [ "${#LORA_MODULES[@]}" -gt 0 ]; then
  LORA_ARGS+=(--enable-lora --max-loras 4 --max-lora-rank 128 --lora-modules "${LORA_MODULES[@]}")
  DEFAULT_EAGER=1
fi

ENFORCE_EAGER="${UZHI_OCR_ENFORCE_EAGER:-${DEFAULT_EAGER}}"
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
  "${LORA_ARGS[@]}"
