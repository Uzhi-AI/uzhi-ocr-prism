#!/usr/bin/env python3
"""Self-contained Uzhi-OCR Prism 3.1 / TeleOCR bridge for vLLM (CUDA v0.11+ & Ascend vllm-ascend v0.23+).

Applies the lightweight ``Qwen2ForCausalLM`` -> ``Qwen3ForCausalLM`` bridge directly
to native ``vllm.model_executor.models.qwen2_5_vl`` (and composite-config
``.get_text_config()`` compatibility on ``qwen3``), preserving native CUDA
FlashAttention, Ascend 910B VisionAttention, ACLGraph, and Multi-LoRA kernels
across vLLM v0.11.x, v0.12+, and vllm-ascend with zero external plugins and zero
weight conversion.
"""

from __future__ import annotations

import importlib.util
import pathlib
import site
import sys


def _locate_vllm_model_file(rel_path: str, module_name: str) -> pathlib.Path | None:
    """Locate a vLLM module file without importing torch/vllm/torch_npu (safe during Docker builds)."""
    roots: list[str] = []
    for getter in (site.getsitepackages,):
        try:
            roots.extend(getter())
        except Exception:
            pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            roots.append(user_site)
    except Exception:
        pass
    roots.extend(p for p in sys.path if p)

    # Resolve editable vLLM installs (e.g. /vllm-workspace/vllm in vllm-ascend containers)
    # purely via filesystem metadata without importing vllm/torch_npu.
    try:
        import importlib.metadata as _md
        import json as _json
        from urllib.parse import unquote, urlparse

        dist = _md.distribution("vllm")
        direct_url = dist.read_text("direct_url.json")
        if direct_url:
            url = str(_json.loads(direct_url).get("url") or "")
            if url.startswith("file://"):
                roots.append(unquote(urlparse(url).path))
    except Exception:
        pass

    for root in list(roots):
        root_p = pathlib.Path(root)
        if not root_p.is_dir():
            continue
        for pth in root_p.glob("*vllm*.pth"):
            try:
                for line in pth.read_text(encoding="utf-8", errors="ignore").splitlines():
                    s = line.strip()
                    if s and not s.startswith("#") and not s.startswith("import "):
                        roots.append(s)
            except Exception:
                pass

    roots.append("/vllm-workspace/vllm")

    seen: set[str] = set()
    for root in roots:
        if not root or root in seen:
            continue
        seen.add(root)
        cand = pathlib.Path(root) / rel_path
        if cand.is_file():
            return cand

    spec = importlib.util.find_spec(module_name)
    if spec and spec.origin:
        return pathlib.Path(spec.origin)
    return None


def main() -> int:
    target = _locate_vllm_model_file(
        "vllm/model_executor/models/qwen2_5_vl.py",
        "vllm.model_executor.models.qwen2_5_vl",
    )
    if target is None:
        print(
            "[Uzhi-OCR-vLLM-Bridge] ERROR: cannot locate vllm/model_executor/models/qwen2_5_vl.py",
            file=sys.stderr,
        )
        return 2

    src = target.read_text(encoding="utf-8")
    old = 'architectures=["Qwen2ForCausalLM"]'
    new = 'architectures=["Qwen3ForCausalLM"]'
    if new in src:
        print(f"[Uzhi-OCR-vLLM-Bridge] Native {target} already configured for Qwen3ForCausalLM.")
    else:
        if old not in src:
            print(
                f"[Uzhi-OCR-vLLM-Bridge] ERROR: expected {old!r} in {target}",
                file=sys.stderr,
            )
            return 3
        target.write_text(src.replace(old, new, 1), encoding="utf-8")
        print(
            f"[Uzhi-OCR-vLLM-Bridge] Patched native {target} -> Qwen3ForCausalLM "
            "(native CUDA / vllm-ascend + Multi-LoRA kernels preserved)."
        )

    q3_path = _locate_vllm_model_file(
        "vllm/model_executor/models/qwen3.py",
        "vllm.model_executor.models.qwen3",
    )
    if q3_path is not None:
        q3_src = q3_path.read_text(encoding="utf-8")
        q3_old = "        config = vllm_config.model_config.hf_config\n"
        q3_new = "        config = vllm_config.model_config.hf_config.get_text_config()\n"
        if q3_new not in q3_src and q3_old in q3_src:
            q3_path.write_text(q3_src.replace(q3_old, q3_new, 1), encoding="utf-8")
            print(
                f"[Uzhi-OCR-vLLM-Bridge] Patched {q3_path} Qwen3ForCausalLM -> .get_text_config() "
                "(composite Qwen2_5_VLConfig compatibility)."
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
