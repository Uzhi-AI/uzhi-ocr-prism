#!/usr/bin/env bash
set -euo pipefail

# Launch Uzhi-OCR Stateless HTTP API Server (canonical POST /parse)
export UZHI_OCR_VLLM_URL="${UZHI_OCR_VLLM_URL:-http://127.0.0.1:8095/v1}"
export UZHI_OCR_MODEL_NAME="${UZHI_OCR_MODEL_NAME:-uzhi-ocr-prism-3.2}"
export UZHI_OCR_HOST="${UZHI_OCR_HOST:-0.0.0.0}"
export UZHI_OCR_PORT="${UZHI_OCR_PORT:-18090}"
export UZHI_OCR_WORKERS="${UZHI_OCR_WORKERS:-1}"

exec uzhi-ocr-serve --host "${UZHI_OCR_HOST}" --port "${UZHI_OCR_PORT}" --workers "${UZHI_OCR_WORKERS}" "$@"
