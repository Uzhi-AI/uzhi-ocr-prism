#!/usr/bin/env bash
set -euo pipefail

# Official OmniDocBench scoring wrapper for Uzhi-OCR-Prism 3.2 predictions.
# Generates an isolated end2end YAML config (match_method: quick_match, CDM enabled)
# and invokes the unmodified official OmniDocBench repository's `pdf_validation.py`.
#
# Usage:
#   bash scripts/score_omnidocbench.sh \
#     --omnidocbench-dir /path/to/OmniDocBench \
#     --gt-json /path/to/OmniDocBench/OmniDocBench.json \
#     --predictions-dir ./runs/uzhi_ocr_prism_32_v16_full/predictions

OMNIDOCBENCH_DIR=""
GT_JSON=""
PREDICTIONS_DIR=""
MATCH_METHOD="quick_match"
WORKERS="${OMNIDOCBENCH_WORKERS:-13}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --omnidocbench-dir) OMNIDOCBENCH_DIR="$2"; shift 2 ;;
    --gt-json) GT_JSON="$2"; shift 2 ;;
    --predictions-dir) PREDICTIONS_DIR="$2"; shift 2 ;;
    --match-method) MATCH_METHOD="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    -h|--help)
      sed -n '3,13p' "$0"
      exit 0
      ;;
    *)
      echo "[score_omnidocbench] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${OMNIDOCBENCH_DIR}" || -z "${GT_JSON}" || -z "${PREDICTIONS_DIR}" ]]; then
  echo "[score_omnidocbench] ERROR: --omnidocbench-dir, --gt-json, and --predictions-dir are required." >&2
  exit 2
fi

OMNIDOCBENCH_DIR="$(cd "${OMNIDOCBENCH_DIR}" && pwd)"
GT_JSON="$(cd "$(dirname "${GT_JSON}")" && pwd)/$(basename "${GT_JSON}")"
PREDICTIONS_DIR="$(cd "${PREDICTIONS_DIR}" && pwd)"

if [[ ! -f "${OMNIDOCBENCH_DIR}/pdf_validation.py" ]]; then
  echo "[score_omnidocbench] ERROR: ${OMNIDOCBENCH_DIR}/pdf_validation.py not found." >&2
  echo "Clone the official repository first: git clone https://github.com/opendatalab/OmniDocBench.git" >&2
  exit 2
fi

TMP_CFG="$(mktemp /tmp/omnidocbench_uzhi_XXXXXX.yaml)"
trap 'rm -f "${TMP_CFG}"' EXIT

cat > "${TMP_CFG}" <<EOF
end2end_eval:
  metrics:
    text_block:
      metric:
        - Edit_dist
    display_formula:
      metric:
        - Edit_dist
        - CDM
      cdm_workers: ${WORKERS}
    table:
      metric:
        - TEDS
        - Edit_dist
      teds_workers: ${WORKERS}
    reading_order:
      metric:
        - Edit_dist
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: ${GT_JSON}
    prediction:
      data_path: ${PREDICTIONS_DIR}
    match_method: ${MATCH_METHOD}
    match_workers: ${WORKERS}
    quick_match_truncated_timeout_sec: 300
    match_timeout_sec: 420
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
EOF

echo "[score_omnidocbench] Running official OmniDocBench pdf_validation.py"
echo "  repo:        ${OMNIDOCBENCH_DIR}"
echo "  gt_json:     ${GT_JSON}"
echo "  predictions: ${PREDICTIONS_DIR}"
echo "  match:       ${MATCH_METHOD}"
echo "  workers:     ${WORKERS}"
echo "  config:      ${TMP_CFG}"

cd "${OMNIDOCBENCH_DIR}"
"${PYTHON_BIN}" pdf_validation.py --config "${TMP_CFG}"
