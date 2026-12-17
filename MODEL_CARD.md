---
license: apache-2.0
language:
  - zh
  - en
  - ja
  - ko
  - multilingual
pipeline_tag: image-text-to-text
library_name: transformers
tags:
  - uzhi-ocr
  - uzhi-ocr-prism
  - ocr
  - document-parsing
  - vision-language-model
  - pdf-to-markdown
  - table-recognition
  - latex-formula
  - smiles
  - omnidocbench
  - vllm
  - ascend
  - apache-2.0
---

# Uzhi-OCR-Prism-3.2 (Apache-2.0)

**Uzhi-OCR-Prism-3.2** is an open-source **1.2B-parameter Apache-2.0** document parsing Vision-Language Model developed by **[KingdomAI (优智科技)](https://github.com/Uzhi-AI)**. Built on the open-source **Qwen vision-language architecture** (`Qwen2.5-VL` vision encoder + `Qwen3` language decoder) with a **unified two-stage parsing design**, Prism converts PDFs, scans, financial filings, academic papers, chemical formulas, and photos into **traceable, structured Markdown and JSON** for LLMs, RAG, and agentic workflows — running unmodified on **NVIDIA GPUs (CUDA)** and **Huawei Ascend & domestic AI accelerators**.

- **License**: Apache License 2.0 (commercial use permitted, see `LICENSE` & `NOTICE`)
- **Public Model Version**: `Uzhi-OCR-Prism-3.2` *(Checkpoint Build `v3.2.3`)*
- **Architecture**: `Qwen2_5_VLForConditionalGeneration` (32-layer ViT + 28-layer LLM, `bfloat16`, `701` tensors, `1,415,072,768` parameters, tied embeddings)
- **Weights SHA-256 (`model.safetensors`)**: `8f8d497ee492779db12536c70225defdf8779c118ba6dda31f7b4698133d19d9`
- **GitHub**: [https://github.com/Uzhi-AI/uzhi-ocr-prism](https://github.com/Uzhi-AI/uzhi-ocr-prism) · **Org**: [https://github.com/Uzhi-AI](https://github.com/Uzhi-AI)
- **Hugging Face**: [https://huggingface.co/Uzhi-AI/Uzhi-OCR-Prism-3.2](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Prism-3.2) · **ModelScope**: [https://modelscope.cn/models/Uzhi-AI/Uzhi-OCR-Prism-3.2](https://modelscope.cn/models/Uzhi-AI/Uzhi-OCR-Prism-3.2)

> **Recommended Flagship Series**: For most real-world workloads (high-throughput RAG, mobile camera photos, blurred/red-stamped scans, charts, and long PDFs), we recommend starting with our flagship **[Uzhi-OCR-Luma-3.1](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.1)** ([GitHub](https://github.com/Uzhi-AI/uzhi-ocr-luma), `0.85B`, `1.5-Stage` with **`10–20×` fewer VLM calls**, `OmniDocBench 97.52% (Official Leaderboard #1)`, `Real5-OmniDocBench 95.57%`, `DP-Bench 98.04%`). Use **Prism 3.2** when you specifically need ultra-dense merged-table precision, chemical SMILES, or **cell-level pixel traceability**.

---

## Key Features

1. **Traceable Output for LLMs, RAG & Agents**: Structured Markdown and JSON with block and per-cell bounding coordinates for reliable source attribution.
2. **Single-Weight Unified Two-Stage Parsing**: Full-page layout analysis, reading-order reconstruction, and high-resolution per-region recognition in one `~2.8 GB` checkpoint — no external layout detector required.
3. **Complex Tables, Formulas & Chemical SMILES**: Merged-cell HTML tables with 14 structured cell data types and cross-page table merging, balanced LaTeX math, and native chemical SMILES recognition.
4. **Multilingual Consistency & Production Stability**: Built-in multilingual script consistency guard, repetition-loop recovery, streaming PDF processing, and per-page fault isolation.
5. **Dual-Ecosystem Hardware Portability**: Standard `Qwen2_5_VLForConditionalGeneration` weights run natively with `vLLM` and `Transformers` across **NVIDIA CUDA GPUs** and **Huawei Ascend & domestic AI accelerators** with zero conversion.

---

## Public Benchmarks & Evaluation

In reproducible internal self-evaluations using unmodified official datasets and scoring scripts, **Uzhi-OCR-Prism-3.2 (`1.2B`, Unified Two-Stage)** achieves:

- **`OmniDocBench v1.6_full` (1,651 pages, Official Maintainer Repro [Issue #288](https://github.com/opendatalab/OmniDocBench/issues/288))**: **`97.79%`** (`97.7910%`) Overall (`Text Edit 0.0276`, `Formula CDM 98.29%`, `Table TEDS 97.85%`, `Table Struct TEDS-S 98.77%`, `Reading Order 0.1177`).
- **`DP-Bench` (200 pages)**: **`97.27%`** Text NID (`Table TEDS 96.83%`, `Table Struct TEDS-S 97.44%`).
- **`CC-OCR Doc` (800 images, 10 subsets)**: **`69.01%`** overall average across all 10 subsets (including native chemical SMILES).
- **`olmOCR-Bench` / `Real5-OmniDocBench` / Domain Sets**: **`80.75%`** Macro on `olmOCR-Bench` (1,403 PDFs), **`89.97%`** on `Real5-OmniDocBench` (243 pages), **`91.38%`** on `Wild-1,350`, **`93.02%`** NumF1 on `FinBlur-40`, and **`91.71%`** on `FinChart-60` (chart plugin).

End-to-end OmniDocBench evaluation scripts (`scripts/eval_omnidocbench.py`, `scripts/score_omnidocbench.sh`) and full reproduction steps are provided in [docs/evaluation.md](https://github.com/Uzhi-AI/uzhi-ocr-prism/blob/main/docs/evaluation.md).

---

## The `Uzhi-OCR` Open-Source Family

| Model | Architecture | Positioning | Status |
| :--- | :--- | :--- | :---: |
| **[Uzhi-OCR-Prism-3.2](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Prism-3.2)** | Unified Two-Stage VLM | High-precision document parsing: general documents, complex tables, formulas, chemical SMILES & domain customization | **Released Now** |
| **[Uzhi-OCR-Luma-3.1](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.1)** | Innovative `1.5-Stage` VLM (`0.85B`) | Low-call (`10–20×` fewer VLM calls), anti-degradation (`Real5-OmniDocBench 95.57%`), charts & high-throughput RAG | **Released Now** |
| **Uzhi-OCR-Zero** | Pure-CPU / Zero-GPU Engine | Zero-GPU cross-platform parser natively supporting **both born-digital PDFs and scanned documents** | *Coming Soon* |

---

## 1-Minute Quickstart

### 1. Serve with `vLLM` (Recommended for Production)

```bash
vllm serve Uzhi-AI/Uzhi-OCR-Prism-3.2 \
  --served-model-name uzhi-ocr-prism-3.2 \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --port 8095
```

### 2. Parse via `uzhi-ocr` CLI / Serving Gateway

```bash
pip install -e ".[serve]"
uzhi-ocr parse document.pdf -o ./out --vllm-url http://127.0.0.1:8095/v1 --model uzhi-ocr-prism-3.2
```

### 3. Direct Inference with `transformers`

```python
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

model_id = "Uzhi-AI/Uzhi-OCR-Prism-3.2"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_id)

image = Image.open("page.png").convert("RGB")
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Extract all text, tables, and formulas from this page."},
        ],
    }
]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)

with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=4096, do_sample=False)

decoded = processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
print(decoded)
```

---

## Important Inference Notes
- **Stage-1**: Resize whole page to `1036×1036` (BICUBIC), prompt `\nAnalyze the image layout.`, `temperature=0.0`, `repetition_penalty=1.0`, `max_tokens=6144`.
- **Stage-2**: Crop each detected region from the original high-res page and decode with `temperature=0.0`, `repetition_penalty=1.0`, `presence_penalty=1.0`, `frequency_penalty=0.005` (tables) or `0.05` (text/formula/code).
- **Script Consistency Guard (`UZHI_OCR_ENABLE_SCRIPT_CONSISTENCY_GUARD=true`)**: Enabled by default to preserve genuine Chinese, English, Japanese, Korean, and bilingual documents while suppressing cross-script artifacts and repetition loops.

## Integrity Verification & License

```bash
sha256sum -c SHA256SUMS.txt
```

Apache-2.0. **Uzhi-OCR-Prism-3.2** is developed by **KingdomAI (优智科技)** based on the open-source Apache-2.0 **Qwen** vision-language architecture (`Qwen2.5-VL` / `Qwen3` ecosystem) and the open-source **TeleOCR** ecosystem. No OmniDocBench evaluation samples were included in KingdomAI's training data. All runtime dependencies use permissive licenses (`Apache-2.0`, `BSD-3-Clause`, `MIT`, `HPND`) with zero GPL/AGPL dependencies (see [THIRD_PARTY_LICENSES.md](https://github.com/Uzhi-AI/uzhi-ocr-prism/blob/main/THIRD_PARTY_LICENSES.md)).
