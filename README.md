<div align="center">

# Uzhi-OCR-Prism-3.2

**Developed by KingdomAI (优智科技) · Compact Apache-2.0 Unified Two-Stage Document Parsing VLM**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Version](https://img.shields.io/badge/Release-3.2-green.svg)](./CHANGELOG.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](./pyproject.toml)
[![OS](https://img.shields.io/badge/OS-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](./pyproject.toml)
[![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20GPU%20%7C%20Huawei%20Ascend-orange.svg)](./docs/deployment.md)
[![GitHub](https://img.shields.io/badge/GitHub-Uzhi--AI%2Fuzhi--ocr--prism-black.svg)](https://github.com/Uzhi-AI/uzhi-ocr-prism)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Uzhi--OCR--Prism--3.2-yellow.svg)](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Prism-3.2)

English | [简体中文](./README_zh-CN.md)

</div>

---

> **Uzhi-OCR** is a family of open-source document parsing models developed by **KingdomAI**. Uzhi (优智) is pronounced "YOU-jee".

**Uzhi-OCR-Prism-3.2** is an open-source **1.2B-parameter Apache-2.0** document parsing vision-language model and lightweight inference SDK developed by **[KingdomAI (优智科技)](https://github.com/Uzhi-AI)**. Built on the open-source **Qwen vision-language architecture** (`Qwen2.5-VL` vision encoder + `Qwen3` language decoder) with a **unified two-stage parsing design**, Prism converts PDFs, scans, financial filings, academic papers, chemical formulas, and document photos into **traceable, structured Markdown and JSON** — ready for LLMs, RAG knowledge bases, and agentic applications. Evaluated across major public benchmarks (`OmniDocBench`, `DP-Bench`, `CC-OCR`, `olmOCR-Bench`, `Real5-OmniDocBench`), Prism 3.2 ranks among the top tier across key dimensions.

> **Recommended Flagship Series**: For most production workloads — including high-throughput RAG, mobile camera photos, blurred/red-stamped scans, charts, and long PDFs — we recommend starting with our flagship **[Uzhi-OCR-Luma-3.1](https://github.com/Uzhi-AI/uzhi-ocr-luma)** ([Hugging Face](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.1), `0.85B`, innovative `1.5-Stage` with **`10–20×` fewer VLM calls**, `OmniDocBench 97.52% (Official Leaderboard #1)`, `Real5-OmniDocBench 95.57%`, `DP-Bench 98.04%`, `olmOCR 83.30%`, `CC-OCR 73.68%`). Choose **Prism 3.2** as your specialist companion when you specifically need peak ultra-dense merged-table accuracy, native chemical SMILES, or **cell-level pixel traceability**.

---

## Key Features

- **Traceable Structured Output for LLMs, RAG & Agents**: Outputs clean Markdown and structured JSON with block-level and per-cell bounding coordinates for reliable source attribution in RAG retrieval and agent workflows.
- **Single-Weight Unified Two-Stage Parsing**: Performs full-page layout analysis, reading-order reconstruction, and high-resolution region recognition within one compact `~2.8 GB` (`bfloat16`) checkpoint — no external layout detector required, deployable on a single consumer GPU.
- **Complex Tables & Rich Scientific Elements**: Reconstructs merged cells (`rowspan`/`colspan`), multi-level headers, and cross-page continued tables with 14 structured cell data types (currency, percentage, date, ID, unit, etc.); supports printed/handwritten LaTeX formulas and **native chemical SMILES** recognition.
- **Multilingual Consistency & Production Stability**: Built-in multilingual script consistency and repetition-loop recovery preserves Chinese, English, Japanese, Korean, and mixed-language documents, paired with bounded-memory streaming PDF processing and per-page fault isolation.
- **Non-Destructive Domain Customization**: Architected so enterprise vertical capabilities (financial filings, stamped forms, chemical structures, industry templates) can be integrated into a single unified weight without degrading general parsing quality.
- **Open Ecosystem & Dual-Hardware Native Deployment**: Fully **Apache-2.0** licensed with zero GPL/AGPL dependencies. Standard `Qwen2_5_VLForConditionalGeneration` weights run out of the box with `vLLM`, `Transformers`, OpenAI-compatible APIs, CLI, and Docker across **NVIDIA GPUs (CUDA)** and **Huawei Ascend & domestic AI accelerators** with zero weight conversion.

---

## How It Works

Uzhi-OCR-Prism parses each page in two stages using the same unified model:

1. **Stage 1 — Global Layout & Reading Order**: Analyzes the full page to locate all structural blocks (titles, paragraphs, tables, formulas, figures, captions, headers/footers) and restore natural reading order.
2. **Stage 2 — Parallel High-Resolution Region Recognition**: Crops each region from the high-resolution image and decodes in parallel:
   - **Tables** → Merged-cell HTML + per-cell coordinates + 14-type structured semantics + optional cross-page table merging
   - **Formulas** → Clean, balanced LaTeX
   - **Chemical Structures** → Canonical SMILES strings
   - **Text & Code** → Clean Markdown with multilingual consistency protection
   - **Charts & Diagrams** *(optional plugins)* → Data tables / editable Mermaid diagrams

---

## The `Uzhi-OCR` Open-Source Family

Explore the full Apache-2.0 lineup at **[github.com/Uzhi-AI](https://github.com/Uzhi-AI)** and **[huggingface.co/Uzhi-AI](https://huggingface.co/Uzhi-AI)**:

| Model | Architecture | Positioning | Status |
| :--- | :--- | :--- | :---: |
| **[Uzhi-OCR-Prism-3.2](https://github.com/Uzhi-AI/uzhi-ocr-prism)** ([Weights](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Prism-3.2)) | Unified Two-Stage VLM (`1.2B`) | **Peak Complex-Table & Born-Digital Precision**: general documents, ultra-dense merged tables, **cell-level pixel coordinates & 14-class semantics**, formulas, chemical SMILES & domain customization | **Released Now** |
| **[Uzhi-OCR-Luma-3.1](https://github.com/Uzhi-AI/uzhi-ocr-luma)** ([Weights](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.1)) | Innovative `1.5-Stage` VLM (`0.85B`, Single-Model) | **Low-Call, Anti-Degradation, Finance, Chart & Value Champion**: `10–20×` fewer VLM calls than 2-stage (`1.00×` VLM call on routine pages, switchable `pure_1pass`), mobile photos, skewed/blurry/red-stamped scans, charts & high-throughput RAG | **Released Now** |
| **Uzhi-OCR-Zero** | Pure-CPU / Zero-GPU Engine | Zero-GPU cross-platform parser natively supporting **both born-digital PDFs and scanned documents** | *Coming Soon* |

### How to Choose: `Prism 3.2 (1.2B)` vs `Luma 3.1 (0.85B)`

| Dimension | **Uzhi-OCR-Prism-3.2 (`1.2B`, Unified `2-Stage`)** | **Uzhi-OCR-Luma-3.1 (`0.85B`, Innovative `1.5-Stage`)** |
| :--- | :--- | :--- |
| **Core Strength** | Peak accuracy on **born-digital precision PDFs**, ultra-dense merged tables, multi-column academic precision & **chemical SMILES** | **`10–20×` fewer VLM calls** (`1.00×` VLM call on routine pages, switchable `pure_1pass`), leading on **mobile camera photos, skewed/curved/blurry/red-stamped scans, charts, long PDFs & multi-script/handwriting** |
| **Traceability** | **Block-level + cell-level pixel coordinates**, multi-level headers & 14-class structured cell semantics (`tables_structured`) | Clean Markdown + HTML tables + LaTeX + **block-level 4-corner coordinates & reading order** |
| **Best-Fit Scenarios** | Financial statements & prospectuses needing maximum table TEDS, **cell-level click-to-highlight audit UIs**, structured table database ingestion & chemical documents | High-throughput enterprise RAG & knowledge bases, smartphone photos, blurred/stamped scans, charts/diagrams, contracts, research reports & large batch PDF processing |

> **Recommended Routing**: Use **[Uzhi-OCR-Luma-3.1](https://github.com/Uzhi-AI/uzhi-ocr-luma)** as the high-efficiency default for routine documents, camera photos, blurred scans, charts, and high-throughput RAG; route to **Uzhi-OCR-Prism-3.2** when pages contain ultra-dense merged tables, chemical structures, or require **cell-level pixel traceability** and structured table semantics.

---

## 1-Minute Quickstart

### Option 1: `vLLM` + CLI / Python SDK (Recommended)

```bash
# 1. Start OpenAI-compatible vLLM server (NVIDIA GPU or Huawei Ascend / domestic accelerator)
vllm serve Uzhi-AI/Uzhi-OCR-Prism-3.2 \
  --served-model-name uzhi-ocr-prism-3.2 \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --port 8095
```

```bash
# 2. Install SDK and parse any PDF or image
pip install -e ".[serve]"
uzhi-ocr parse sample.pdf -o ./output --vllm-url http://127.0.0.1:8095/v1 --model uzhi-ocr-prism-3.2
```

```python
from uzhi_ocr import UzhiOCRClient, UzhiOCRConfig

with UzhiOCRClient(UzhiOCRConfig(vllm_url="http://127.0.0.1:8095/v1", model_name="uzhi-ocr-prism-3.2")) as client:
    result = client.parse_file("sample.pdf")
    print(result["md_content"])          # Clean Markdown with HTML tables & LaTeX formulas
    print(result["tables_structured"])   # Structured tables with cell coordinates & 14 data types
```

### Option 2: Docker Deployment (NVIDIA CUDA / Huawei Ascend)

```bash
# Default: NVIDIA CUDA (x86_64)
cd docker && UZHI_OCR_MODEL=Uzhi-AI/Uzhi-OCR-Prism-3.2 docker compose up -d

# Huawei Ascend & domestic ARM64 accelerators (identical safetensors weights, zero conversion)
cd docker && UZHI_OCR_MODEL_DIR=/models/Uzhi-OCR-Prism-3.2 ASCEND_RT_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.ascend.yml up -d
```

Call the HTTP API **`POST /parse`** on `:18090`:

```bash
curl -X POST http://127.0.0.1:18090/parse \
  -F "file=@sample.pdf" \
  -F "return_md=true" \
  -F "return_tables_structured=true"
```

---

## Public Benchmarks & OmniDocBench Evaluation

In reproducible internal self-evaluations using unmodified official datasets and scoring scripts, **Uzhi-OCR-Prism-3.2 (`1.2B`, Unified Two-Stage)** achieves the following results:

- **Comprehensive Document Parsing (`OmniDocBench v1.6_full`, 1,651 pages, Official Maintainer Repro [Issue #288](https://github.com/opendatalab/OmniDocBench/issues/288))**: **`97.79%`** (`97.7910%`) Overall (`Text Edit 0.0276`, `Formula CDM 98.29%`, `Table TEDS 97.85%`, `Table Struct TEDS-S 98.77%`, `Reading Order 0.1177`).
- **Complex Multi-Column Layouts (`DP-Bench`, 200 pages)**: **`97.27%`** Text NID (`Table TEDS 96.83%`, `Table Struct TEDS-S 97.44%`).
- **Scans, Multi-Script & Chemical SMILES (`CC-OCR Doc`, 800 images, 10 subsets)**: **`69.01%`** overall average across all 10 subsets (including native chemical SMILES).
- **Long PDFs & Degraded Scans**: **`80.75%`** Macro on `olmOCR-Bench` (1,403 PDFs), **`89.97%`** on `Real5-OmniDocBench` (243 pages), **`91.38%`** on `Wild-1,350`, **`93.02%`** NumF1 on `FinBlur-40`, and **`91.71%`** on `FinChart-60` (chart plugin).

> These figures reflect our internal cold-start reproductions with unmodified official evaluation scripts. Authoritative comparative leaderboard rankings are best produced by independent benchmark maintainers and community evaluations.

### Reproduce OmniDocBench (`1,651` Pages)

```bash
# 1. Start vLLM backend (NVIDIA CUDA, or scripts/launch_vllm_ascend.sh for Huawei Ascend)
UZHI_OCR_MODEL=Uzhi-AI/Uzhi-OCR-Prism-3.2 bash scripts/launch_vllm.sh

# 2. Run inference to generate predictions/*.md (resumable)
UZHI_OCR_TEMPERATURE=0.0 python3 scripts/eval_omnidocbench.py \
  --vllm-url http://127.0.0.1:8095/v1 \
  --vllm-model uzhi-ocr-prism-3.2 \
  --images /path/to/OmniDocBench/images \
  --gt-json /path/to/OmniDocBench/OmniDocBench.json \
  --output ./runs/uzhi_ocr_prism_32_v16_full \
  --enable-tts

# 3. Score with the unmodified official OmniDocBench repository
bash scripts/score_omnidocbench.sh \
  --omnidocbench-dir /path/to/OmniDocBench \
  --gt-json /path/to/OmniDocBench/OmniDocBench.json \
  --predictions-dir ./runs/uzhi_ocr_prism_32_v16_full/predictions
```

Pass `--no-tts` to `scripts/eval_omnidocbench.py` for fast raw evaluation. Full evaluation setup is in [docs/evaluation.md](./docs/evaluation.md); deployment options and environment variables are in [docs/deployment.md](./docs/deployment.md).

---

## Model Weights & Integrity Verification

- **Model Hub**: [Hugging Face (`Uzhi-AI/Uzhi-OCR-Prism-3.2`)](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Prism-3.2) | [ModelScope (`Uzhi-AI/Uzhi-OCR-Prism-3.2`)](https://modelscope.cn/models/Uzhi-AI/Uzhi-OCR-Prism-3.2)
- **Architecture**: `Qwen2_5_VLForConditionalGeneration` (`bfloat16`, `701` tensors, `1,415,072,768` parameters, tied embeddings)
- **Weights SHA-256 (`model.safetensors`, build `v3.2.3`)**: `8f8d497ee492779db12536c70225defdf8779c118ba6dda31f7b4698133d19d9`

```bash
sha256sum -c SHA256SUMS.txt
```

---

## License & Acknowledgements

**Uzhi-OCR-Prism-3.2** is developed and maintained by **KingdomAI (优智科技)** based on the open-source Apache-2.0 **Qwen** vision-language architecture (`Qwen2.5-VL` / `Qwen3` ecosystem) and the open-source **TeleOCR** ecosystem. No OmniDocBench evaluation samples were included in KingdomAI's training data. Released under the [Apache-2.0 License](./LICENSE). See [NOTICE](./NOTICE) and [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md) for attributions and dependency licenses.

## Citation

```bibtex
@misc{uzhiocrprism2026,
  title  = {Uzhi-OCR-Prism-3.2: A Compact Unified Two-Stage Vision-Language Model for Document Parsing},
  author = {KingdomAI},
  year   = {2026},
  url    = {https://github.com/Uzhi-AI/uzhi-ocr-prism}
}
```
