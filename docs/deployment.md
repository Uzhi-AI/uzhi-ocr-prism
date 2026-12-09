# Production Deployment Guide

**Uzhi-OCR-Prism-3.2** (by **KingdomAI / 优智科技**) runs identically on **NVIDIA CUDA GPUs** and **Huawei Ascend & domestic AI accelerators** (`vllm-ascend:v0.23.0+`) using the exact same `safetensors` weights (**zero weight conversion**).

---

## Option A: NVIDIA CUDA (`x86_64`) via Docker Compose

```bash
cd docker
export UZHI_OCR_MODEL=Uzhi-AI/Uzhi-OCR-Prism-3.2
# Optional: enable built-in high-accuracy TTS preset
# export UZHI_OCR_ENABLE_TTS=true
docker compose up -d --build
```

Compose builds `docker/Dockerfile.vllm-nvidia` and `docker/Dockerfile.serve`, binding host ports `8095` (vLLM) and `18090` (canonical HTTP API `POST /parse` + `GET /health`) to `127.0.0.1`. For remote clients, set `UZHI_OCR_SERVE_API_TOKEN` before startup and expose `:18090` through a TLS reverse proxy on the host.

## Option A2: Huawei Ascend (`ARM64`) via Docker Compose

```bash
cd docker
export UZHI_OCR_MODEL_DIR=/models/Uzhi-OCR-Prism-3.2
export ASCEND_RT_VISIBLE_DEVICES=0
docker compose -f docker-compose.ascend.yml up -d --build
```

`docker/docker-compose.ascend.yml` builds `docker/Dockerfile.vllm-ascend` (based on `quay.io/ascend/vllm-ascend:v0.23.0`) + multi-arch `docker/Dockerfile.serve`, mounts `/dev/davinci0`, `/dev/davinci_manager`, `/dev/devmm_svm`, `/dev/hisi_hdc`, and `/usr/local/Ascend/driver`, and exposes `POST /parse` on `:18090`.

## Multi-Arch Build & Air-Gapped Tarball Packaging (`scripts/build_images.sh`)

```bash
# Build x86_64 NVIDIA CUDA + Serve images on a CUDA host
bash scripts/build_images.sh --arch amd64 --target all --tag 3.2

# Build ARM64 Huawei Ascend + Serve images on an Ascend host
bash scripts/build_images.sh --arch arm64 --target all --tag 3.2

# Export offline .tar.gz + .sha256 archives for air-gapped deployment
bash scripts/build_images.sh --arch amd64 --target all --tag 3.2 --export-tar ./dist_images
```

> **vLLM Bridge Note**: Uzhi-OCR-Prism-3.2 pairs a `Qwen2.5-VL` vision encoder with a `Qwen3` language decoder. `scripts/patch_teleocr_vllm.py` applies the lightweight `Qwen2ForCausalLM` → `Qwen3ForCausalLM` bridge (plus `.get_text_config()`) directly to native vLLM across `vllm>=0.11.2` and `vllm-ascend>=0.23.0` with zero weight conversion (invoked automatically by Docker builds and launch scripts).

## Option B: NVIDIA CUDA via Launch Scripts

```bash
# Terminal 1: Install and start vLLM backend
python -m pip install -e ".[serve]" "vllm==0.11.2"
UZHI_OCR_MODEL=Uzhi-AI/Uzhi-OCR-Prism-3.2 bash scripts/launch_vllm.sh

# Terminal 2: HTTP API Server (default port: 18090)
UZHI_OCR_VLLM_URL=http://127.0.0.1:8095/v1 \
UZHI_OCR_MODEL_NAME=uzhi-ocr-prism-3.2 \
uzhi-ocr-serve --host 127.0.0.1 --port 18090
```

## Option C: Huawei Ascend (`vllm-ascend:v0.23.0+`, Zero Weight Conversion)

Inside the official `quay.io/ascend/vllm-ascend:v0.23.0` container (with `/usr/local/Ascend/driver` mounted):

```bash
UZHI_OCR_MODEL=/models/Uzhi-OCR-Prism-3.2 \
ASCEND_RT_VISIBLE_DEVICES=0 \
bash scripts/launch_vllm_ascend.sh
```

---

## Live Deployment Verification

Run the zero-dependency verifier to validate `/v1/models`, `/health`, structured table extraction, and zero repetition loops:

```bash
python3 scripts/verify_deployment.py \
  --vllm-url http://127.0.0.1:8095/v1 \
  --serve-url http://127.0.0.1:18090 \
  --require-models uzhi-ocr-prism-3.2 \
  --pdf sample.pdf
```

---

## HTTP API Endpoints

### 1. Synchronous Parse (`POST /parse`)

```bash
curl -X POST http://127.0.0.1:18090/parse \
  -F "file=@sample.pdf" \
  -F "return_md=true" \
  -F "return_content_list=true" \
  -F "return_tables_structured=true"
```

Response fields per document (`results[stem]`):
- `md_content`: Clean Markdown (HTML tables, `$$...$$` LaTeX formulas, SMILES).
- `content_list`: Block-level items with normalized `[0..1000]` bboxes and `page_idx` for RAG source attribution.
- `middle_json`: Page geometry (`page_size`) and `para_blocks` with pixel bboxes & rotation angles.
- `tables_structured` *(enabled by default)*: Structured JSON for every table containing `num_rows`, `num_cols`, `header_row_indices`, `col_headers`, `rows`, `cells` (exact `row_idx`, `col_idx`, `row_span`, `col_span`, per-cell bbox, 14-class `cell_type`, `parsed_value`, `unit`), and `row_records`.
- `merged_tables` *(when `merge_cross_page_tables=true`)*: Merged multi-page continued tables with repeated-header deduplication.
- `page_metrics`: Per-page latency, retry status, and error isolation telemetry.

### 2. Observability Endpoints
- `GET /health` (aliases: `/healthz`, `/readyz`): Service readiness and active capability flags.
- `GET /v1/models`: Configured base model (`uzhi-ocr-prism-3.2`) and optional mounted Multi-LoRA specialist IDs.
- `GET /v1/metrics`: Runtime counters (pages processed, TTS triggers/changes, loop retries, fault recoveries, structured tables extracted).

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `UZHI_OCR_MODEL` | `Uzhi-AI/Uzhi-OCR-Prism-3.2` | Local weights path or HF model ID used by launch scripts and Compose |
| `UZHI_OCR_VLLM_PORT` | `8095` | vLLM inference port |
| `UZHI_OCR_GPU_UTIL` / `UZHI_OCR_NPU_UTIL` | `0.85` | vLLM GPU/NPU memory utilization ratio |
| `UZHI_OCR_MAX_MODEL_LEN` | `32768` (CUDA) / `16384` (Ascend) | Maximum vLLM sequence length |
| `UZHI_OCR_MAX_NUM_SEQS` | `64` | Maximum concurrent sequences in vLLM |
| `UZHI_OCR_ENFORCE_EAGER` | `0` (`1` with LoRA) | Huawei Ascend ACLGraph / eager mode override in `scripts/launch_vllm_ascend.sh` |
| `UZHI_OCR_VLLM_URL` | `http://127.0.0.1:8095/v1` | OpenAI-compatible vLLM endpoint (supports comma-separated load balancing) |
| `UZHI_OCR_MODEL_NAME` | `uzhi-ocr-prism-3.2` | Served base model name in vLLM |
| `UZHI_OCR_API_KEY` | `EMPTY` | Optional Bearer key sent to upstream vLLM servers |
| `UZHI_OCR_HOST` / `UZHI_OCR_PORT` | `0.0.0.0` / `18090` | Bind host & port for `uzhi-ocr-serve` |
| `UZHI_OCR_WORKERS` | `1` | Uvicorn worker process count |
| `UZHI_OCR_SERVE_API_TOKEN` | `""` | Optional inbound Bearer / `X-API-Key` token protecting `/parse` and `/v1/metrics` |
| `UZHI_OCR_MAX_UPLOAD_BYTES` | `104857600` (`100 MiB`) | Streaming per-file upload cap on `/parse` |
| `UZHI_OCR_CHART_LORA_MODEL` / `DIAGRAM_LORA_MODEL` | `""` | Optional Multi-LoRA served names for chart/diagram plugins |
| `UZHI_OCR_ENABLE_TTS` | `false` | Single-switch high-accuracy **TTS** preset (`true` for evaluation; `false` for fast serving) |
| `UZHI_OCR_ENABLE_TABLE_SEMANTICS` | `true` | Emit `tables_structured` with cell coordinates and 14 cell data types |
| `UZHI_OCR_ENABLE_MERGE_CROSS_PAGE_TABLES` | `false` | Merge cross-page continued tables into `merged_tables` |
| `UZHI_OCR_ENABLE_SCRIPT_CONSISTENCY_GUARD` | `true` | Multilingual script consistency & repetition-loop hygiene guard |
| `UZHI_OCR_VLM_CONCURRENCY` | `32` | Max concurrent Stage-2 block requests |
| `UZHI_OCR_PAGE_WORKERS` | `8` (`12` in Compose) | Max concurrent pages parsed per document |
| `UZHI_OCR_MAX_INFLIGHT_PAGES` | `0` (`max(2*workers,16)`) | Bounded streaming PDF rasterization window in RAM |
| `UZHI_OCR_MAX_RENDER_EDGE` | `4096` | Max rendered long-edge px (protects against oversized PDF pages) |
| `UZHI_OCR_DEFAULT_DPI` | `220` | Default PDF rendering DPI |
| `UZHI_OCR_ENABLE_PAGE_FAULT_ISOLATION` | `true` | Isolate single-page errors with adaptive downscale retry |
| `UZHI_OCR_STAGE2_MAX_EDGE` / `STAGE2_TABLE_MAX_EDGE` | `3584` | Max long-side pixels for Stage-2 crops |
| `UZHI_OCR_STAGE2_TABLE_MAX_PIXELS` | `3600000` | Pixel-budget cap for mega-tables (`0` disables cap) |
| `UZHI_OCR_LOOP_RETRY_REPETITION_PENALTY` | `1.08` | Step-1 repetition penalty on degenerate-loop retries |
| `UZHI_OCR_LOOP_RETRY_MAX_ATTEMPTS` | `2` | Maximum stepped retry attempts (`1`–`3`) |
