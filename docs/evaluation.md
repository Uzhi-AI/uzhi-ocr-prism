# Evaluation & Reproduction Guide

> **Note**: Authoritative comparative scores are best produced by independent benchmark maintainers and community evaluations. The commands below provide the end-to-end reproduction procedure for **Uzhi-OCR-Prism-3.2**.

---

## A. OmniDocBench (`v1.6_full`, 1,651 Pages)

### 1. Launch `Uzhi-OCR-Prism-3.2` on `vLLM` (Default Port `8095`)

**NVIDIA CUDA**:
```bash
python -m pip install -e ".[serve]" "vllm==0.11.2"
UZHI_OCR_MODEL=Uzhi-AI/Uzhi-OCR-Prism-3.2 bash scripts/launch_vllm.sh
```

**Huawei Ascend & Domestic AI Accelerators (`vllm-ascend:v0.23.0+`, ACLGraph enabled)**:
```bash
UZHI_OCR_MODEL=/path/to/Uzhi-OCR-Prism-3.2 ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/launch_vllm_ascend.sh
```

### 2. Run Inference on All 1,651 Pages (`scripts/eval_omnidocbench.py`)

```bash
UZHI_OCR_TEMPERATURE=0.0 python3 scripts/eval_omnidocbench.py \
  --vllm-url http://127.0.0.1:8095/v1 \
  --vllm-model uzhi-ocr-prism-3.2 \
  --images /path/to/OmniDocBench/images \
  --gt-json /path/to/OmniDocBench/OmniDocBench.json \
  --output ./runs/uzhi_ocr_prism_32_v16_full \
  --enable-tts \
  --concurrency 8 \
  --block-workers 4
```

- `scripts/eval_omnidocbench.py` runs the unified two-stage model with the built-in high-accuracy TTS preset enabled by default (`--enable-tts`) and defaults `--vllm-url` to `http://127.0.0.1:8095/v1`.
- Pass `--no-tts` (or set `UZHI_OCR_ENABLE_TTS=false`) for fast single-pass raw evaluation.
- Resumable by default: existing `.md` files under `<output>/predictions/` are skipped automatically on re-runs.

### 3. Score with the Unmodified Official OmniDocBench Evaluator (`scripts/score_omnidocbench.sh`)

```bash
git clone https://github.com/opendatalab/OmniDocBench.git /path/to/OmniDocBench

bash scripts/score_omnidocbench.sh \
  --omnidocbench-dir /path/to/OmniDocBench \
  --gt-json /path/to/OmniDocBench/OmniDocBench.json \
  --predictions-dir ./runs/uzhi_ocr_prism_32_v16_full/predictions
```

For exact visual CDM parity with the official OmniDocBench leaderboard (`configs/end2end.yaml`, `match_method: quick_match`, `CDM` enabled), run the scorer inside a **Debian 12/13 (bookworm/trixie)** environment with:
- `texlive-base` / `texlive-latex-extra` / `texlive-fonts-recommended` / `texlive-science` / `texlive-lang-chinese` / `latex-cjk-chinese` / `latex-cjk-chinese-arphic-gkai00mp` (**TeX Live 2022+**)
- `latexml` (`>= 0.8.7`)
- `imagemagick` (PDF read/write enabled in `policy.xml`) & `ghostscript` (`>= 10.0`)
- Official OmniDocBench Python pins (`evaluate==0.4.3`, `pylatexenc==2.10`, `apted==1.0.3`, `Levenshtein==0.25.1`, `numpy==1.24.4`, `pyarrow<19`)

### Release Checkpoint Provenance
- **Public Model Version**: `Uzhi-OCR-Prism-3.2` *(Checkpoint Build `v3.2.3`, Apache-2.0)*
- **Weights (`model.safetensors`)**: `bfloat16`, `701` tensors, `1,415,072,768` parameters, SHA-256 `8f8d497ee492779db12536c70225defdf8779c118ba6dda31f7b4698133d19d9`
- **Architecture & Data Integrity**: Built by **KingdomAI (优智科技)** on the open-source Apache-2.0 **Qwen** vision-language architecture (`Qwen2.5-VL` / `Qwen3` ecosystem). No OmniDocBench samples were included in KingdomAI's training data.

---

## B. Official DP-Bench (`upstage/dp-bench`, 200 Pages)

- **Dataset & Scorer**: Official Hugging Face dataset `upstage/dp-bench` (`200` PDF pages) and unmodified official `evaluate.py`.
- **Protocol**: Render each page with `pypdfium2`, run two-stage `UzhiOCRClient`, and export elements in DP-Bench JSON format.

---

## C. Official CC-OCR — Document Parsing Track (`wulipc/CC-OCR`, 10 Subsets, 800 Images)

- **Dataset & Scorer**: Official `wulipc/CC-OCR` `doc_parsing` track (`10` TSV subsets, `800` images) and official `wulipc/CC-OCR` evaluators (`TEDS` for 4 table subsets, `1-NED` for document, handwritten formula, and handwritten molecular SMILES subsets).
- **Protocol**: Native Stage-2 `NATIVE_PROMPTS["table"]` (OTSL → HTML) for table subsets, native Stage-2 `formula` (LaTeX) for formula subsets, and two-stage `UzhiOCRClient` for document subsets.

---

## D. Official olmOCR-Bench (`allenai/olmOCR-bench`, 1,403 Pages, 8 Subtracks)

- **Dataset & Scorer**: Official `allenai/olmOCR-bench` (`1,403` PDF pages across 8 subtracks) and unmodified official test verifier.
- **Protocol**: Run `UzhiOCRClient` with default `UZHI_OCR_ENABLE_SCRIPT_CONSISTENCY_GUARD=true` and export per-page Markdown for official olmOCR-Bench evaluation.
