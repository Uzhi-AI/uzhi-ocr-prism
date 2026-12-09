# Third-Party Licenses & Dependency Compliance

**Uzhi-OCR** (by **KingdomAI / 优智科技**) is released under the [Apache License 2.0](./LICENSE).

All runtime, serving, and development dependencies declared in [`pyproject.toml`](./pyproject.toml) use **commercial-friendly open-source licenses** (`Apache-2.0`, `BSD-3-Clause`, `MIT`, `HPND`, `PSF-2.0`, and weak file-level `MPL-2.0` for `certifi`/`orjson`). **There are zero GPL, LGPL, or AGPL dependencies in Uzhi-OCR.**

---

## Core Runtime Dependencies (`pip install uzhi-ocr`)

| Package | Version Spec | License | Purpose |
| :--- | :--- | :--- | :--- |
| [`pypdfium2`](https://github.com/pypdfium2-team/pypdfium2) (and bundled Google PDFium) | `>=4.30.0` | Apache-2.0 / BSD-3-Clause | Thread-safe, bounded-memory PDF rasterization (replaces copyleft/AGPL PDF renderers) |
| [`Pillow`](https://github.com/python-pillow/Pillow) | `>=10.0.0` | MIT-CMU (HPND) | Image loading, cropping, resizing, and PNG/JPEG encoding |
| [`httpx`](https://github.com/encode/httpx) | `>=0.27.0` | BSD-3-Clause | Sync & async HTTP/1.1 Keep-Alive client for OpenAI-compatible vLLM APIs |
| [`rapidfuzz`](https://github.com/rapidfuzz/RapidFuzz) | `>=3.0.0` | MIT | Fast C++ Levenshtein similarity for deterministic TTS v3.1 formula MBR consensus |
| [`numpy`](https://numpy.org/) | `>=1.24.0` | BSD-3-Clause | Fast vectorized projection profiles for opt-in pure-geometry auto-deskew |

## Optional Serving Dependencies (`pip install uzhi-ocr[serve]`)

| Package | Version Spec | License | Purpose |
| :--- | :--- | :--- | :--- |
| [`fastapi`](https://github.com/fastapi/fastapi) | `>=0.111.0` | MIT | HTTP API framework (`/parse`, `/file_parse`, `/v1/models`, `/v1/metrics`, `/health`) |
| [`uvicorn`](https://github.com/encode/uvicorn) | `>=0.30.0` | BSD-3-Clause | ASGI server (`uvicorn[standard]` transitive deps: `click` BSD-3, `h11` MIT, `httptools` MIT, `pyyaml` MIT, `uvloop` MIT/Apache-2.0, `watchfiles` MIT, `websockets` BSD-3) |
| [`python-multipart`](https://github.com/Kludex/python-multipart) | `>=0.0.9` | Apache-2.0 | Multipart file uploads for `/parse` and `/file_parse` |
| [`orjson`](https://github.com/ijl/orjson) | `>=3.10.0` | MPL-2.0 AND (Apache-2.0 OR MIT) | Fast JSON serialization (`ORJSONResponse`) |
| [`opencv-python-headless`](https://github.com/opencv/opencv-python) | `>=4.8.0` | Apache-2.0 | Optional fast morphological black-hat & affine warp acceleration for opt-in auto-deskew (pure NumPy/PIL fallback when absent) |

## Recommended Inference Backends (User-Deployed)

| Project | License | Purpose |
| :--- | :--- | :--- |
| [`vllm`](https://github.com/vllm-project/vllm) | Apache-2.0 | High-throughput OpenAI-compatible VLM & Multi-LoRA inference on NVIDIA CUDA |
| [`vllm-ascend`](https://github.com/vllm-project/vllm-ascend) | Apache-2.0 | Native OpenAI-compatible VLM & Multi-LoRA inference on Huawei Ascend 910B NPUs |

## Development & CI Dependencies (`pip install uzhi-ocr[dev]`)

| Package | Version Spec | License | Purpose |
| :--- | :--- | :--- | :--- |
| [`pytest`](https://github.com/pytest-dev/pytest) | `>=8.0.0` | MIT | Unit and API integration test suite |
| [`ruff`](https://github.com/astral-sh/ruff) | `>=0.6.0` | MIT | Static linting and code style verification |

## Upstream Open-Source Model & Benchmark Attributions

See [`NOTICE`](./NOTICE) for full attributions:

- **TeleOCR** (`Apache-2.0`): Base 1.2B document parsing architecture and two-stage prompt protocol.
- **Qwen2.5-VL & Qwen3** (`Apache-2.0`): Vision encoder and language model backbone.
- **OmniDocBench** (`Apache-2.0`): Evaluation specification and official visual CDM scoring pipeline.

---

## Commercial Compliance Verification

- **AGPL / GPL / LGPL runtime dependencies**: **None (0)**
- **PDF rendering backend**: **`pypdfium2` (`Apache-2.0 / BSD-3-Clause`)** — strictly verified in CI with zero copyleft PDF libraries in `pyproject.toml`, `src/`, or `tests/`.
