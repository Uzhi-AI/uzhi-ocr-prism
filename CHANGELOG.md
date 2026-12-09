# Changelog

All notable changes to **Uzhi-OCR-Prism** (by **KingdomAI / 优智科技**) are documented in this file.

## [3.2.3] - 2026-12-07

### Public Release (`Uzhi-OCR-Prism-3.2`, Build `v3.2.3`)
- **Unified Two-Stage Release Weight** (`model.safetensors`, SHA-256 `8f8d497ee492779db12536c70225defdf8779c118ba6dda31f7b4698133d19d9`):
  - Compact `bfloat16` checkpoint (`Qwen2_5_VLForConditionalGeneration`, `701` tensors, `1,415,072,768` parameters, tied embeddings) running unmodified across **NVIDIA CUDA GPUs** and **Huawei Ascend & domestic AI accelerators**.
- **Streamlined Open-Source Inference & Serving SDK**:
  - Focused the public `uzhi-ocr` package on core unified two-stage parsing (`UzhiOCRClient`), traceable structured output (`content_list`, `middle_json`, `tables_structured` with per-cell coordinates & 14 cell data types, optional cross-page continued table merging), multilingual script consistency guard, CLI (`uzhi-ocr`), FastAPI HTTP gateway (`uzhi-ocr-serve`), and multi-arch Docker packaging.
- **Turnkey OmniDocBench Evaluation Scripts**:
  - Updated `scripts/eval_omnidocbench.py` for `Uzhi-OCR-Prism-3.2` and added `scripts/score_omnidocbench.sh` wrapper for invoking the unmodified official OmniDocBench evaluator (`pdf_validation.py`), documented end-to-end in [docs/evaluation.md](./docs/evaluation.md).

## [3.2.1] - 2026-12-06

### Added & Upgraded
- **Native Chemical SMILES & Output Hygiene**:
  - Added native chemical SMILES recognition within the unified checkpoint.
  - Added short-period repetition recovery, non-blanking HTML table loop salvage, sparse prose-table demotion, LaTeX/integral syntax repair, and cross-block body dehyphenation.

## [3.1.2] - 2026-12-05

### Added & Upgraded
- **Cross-Page Continued Table Merger (`uzhi_ocr.table_semantics.merge_cross_page_tables`)**:
  - Deterministic multi-page table stitching with repeated-header deduplication.
- **Output Hygiene & Serving Hardening**:
  - Strengthened LaTeX delimiter hygiene, bilingual EN+ZH protection in `script_guard`, and streaming upload size capping on `POST /parse`.

## [3.1.1] - 2026-12-04

### Added & Upgraded
- **Multilingual Script Consistency & Loop Guard (`uzhi_ocr.script_guard`)**:
  - Two-pass script consistency, repetition-loop, and residual markup hygiene guard preserving genuine Chinese, English, Japanese, Korean, and mixed-language documents.
- **Multi-Arch Docker Packaging (`x86_64` NVIDIA CUDA + `ARM64` Huawei Ascend)**:
  - Added `docker/Dockerfile.vllm-nvidia`, `docker/Dockerfile.vllm-ascend`, `docker/docker-compose.ascend.yml`, and `scripts/build_images.sh` with offline `.tar.gz` export.

## [1.0.0] - 2026-12-04

### Added
- **Initial Open-Source Release (`uzhi-ocr` SDK & Serving Stack)**:
  - Unified two-stage PDF/image parsing (`uzhi-ocr parse`), FastAPI HTTP serving (`uzhi-ocr-serve`), structured table semantics & per-cell coordinates (`tables_structured`), single-switch TTS preset (`--enable-tts`), optional Multi-LoRA figure specialist hooks, and dual **NVIDIA CUDA** / **Huawei Ascend** launch scripts.
