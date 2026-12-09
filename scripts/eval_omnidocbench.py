#!/usr/bin/env python3
"""Reproducible OmniDocBench v1.6_full inference script for Uzhi-OCR-Prism 3.2 via vLLM.

Generates per-page Markdown predictions under ``<output>/predictions/*.md`` ready for
official OmniDocBench evaluation (see ``scripts/score_omnidocbench.sh`` and ``docs/evaluation.md``).

Defaults to the built-in high-accuracy TTS preset on the unified two-stage model.
Pass ``--no-tts`` (or set ``UZHI_OCR_ENABLE_TTS=false``) for fast single-pass raw mode.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from PIL import Image

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if _REPO_SRC.is_dir() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from uzhi_ocr import UzhiOCRClient, UzhiOCRConfig, blocks_to_artifacts  # noqa: E402
from uzhi_ocr.config import DEFAULT_MODEL_NAME, DEFAULT_VLLM_URL, env_bool, env_float, env_str  # noqa: E402


def _load_image_names(gt_json: Path | None, names_txt: Path | None, images_dir: Path) -> list[str]:
    if names_txt is not None:
        return [line.strip() for line in names_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    if gt_json is not None:
        rows = json.loads(gt_json.read_text(encoding="utf-8"))
        return [Path(r["page_info"]["image_path"]).name for r in rows]
    return sorted(p.name for p in images_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vllm-url",
        default=env_str("VLLM_URL", DEFAULT_VLLM_URL),
        type=str,
        help=f"OpenAI-compatible vLLM base URL (default: UZHI_OCR_VLLM_URL or {DEFAULT_VLLM_URL})",
    )
    parser.add_argument(
        "--vllm-model",
        default=env_str("MODEL_NAME", DEFAULT_MODEL_NAME, strip=True),
        type=str,
        help=f"Served model name in vLLM (default: UZHI_OCR_MODEL_NAME or {DEFAULT_MODEL_NAME})",
    )
    parser.add_argument("--api-key", default=None, type=str, help="Optional vLLM API key (default: UZHI_OCR_API_KEY)")
    parser.add_argument("--images", required=True, type=Path, help="Directory of OmniDocBench page images")
    parser.add_argument("--output", required=True, type=Path, help="Output directory for predictions/ and eval_summary.json")
    parser.add_argument("--gt-json", type=Path, default=None, help="Optional OmniDocBench.json to determine evaluation page list")
    parser.add_argument("--names-txt", type=Path, default=None, help="Optional newline-delimited list of image filenames to evaluate")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent pages in flight (default: 8)")
    parser.add_argument("--block-workers", type=int, default=4, help="Stage-2 block concurrency multiplier per page (default: 4)")
    parser.add_argument("--stage2-max-edge", type=int, default=None)
    parser.add_argument("--stage2-table-max-edge", type=int, default=None)
    parser.add_argument("--min-image-long-edge", type=int, default=None)
    tts_group = parser.add_mutually_exclusive_group()
    tts_group.add_argument(
        "--enable-tts",
        dest="enable_tts",
        action="store_true",
        default=None,
        help="Enable single-model high-accuracy TTS preset (default for benchmark evaluation)",
    )
    tts_group.add_argument(
        "--no-tts",
        dest="enable_tts",
        action="store_false",
        default=None,
        help="Disable TTS for fast single-pass raw evaluation",
    )
    parser.add_argument("--disable-loop-retry", action="store_true", help="Disable degenerate loop retry")
    parser.add_argument("--timeout-sec", type=float, default=None)
    return parser


def resolve_eval_config(args: argparse.Namespace) -> UzhiOCRConfig:
    enable_tts = env_bool("ENABLE_TTS", True) if args.enable_tts is None else bool(args.enable_tts)
    cfg = UzhiOCRConfig(
        vllm_url=args.vllm_url,
        model_name=args.vllm_model,
        vlm_concurrency=args.concurrency * args.block_workers,
        page_workers=args.concurrency,
        enable_tts=enable_tts,
        enable_figure_specialists=False,
        enable_table_semantics=False,
    )
    if args.stage2_max_edge is not None:
        cfg.stage2_max_edge = int(args.stage2_max_edge)
    if args.stage2_table_max_edge is not None:
        cfg.stage2_table_max_edge = int(args.stage2_table_max_edge)
    if args.min_image_long_edge is not None:
        cfg.min_image_long_edge = int(args.min_image_long_edge)
    if args.disable_loop_retry:
        cfg.enable_loop_retry = False
    if args.timeout_sec is not None:
        cfg.timeout_sec = float(args.timeout_sec)
    else:
        cfg.timeout_sec = env_float("TIMEOUT_SEC", 600.0)
    if args.api_key is not None:
        cfg.api_key = args.api_key
    return cfg


async def _run_eval(args: argparse.Namespace) -> int:
    cfg = resolve_eval_config(args)
    client = UzhiOCRClient(cfg)
    try:
        names = _load_image_names(args.gt_json, args.names_txt, args.images)
        missing = [n for n in names if not (args.images / n).is_file()]
        if missing:
            sample = ", ".join(missing[:5])
            print(
                f"[Uzhi-OCR Eval ERROR] Missing {len(missing)}/{len(names)} image(s) under {args.images}: {sample}",
                file=sys.stderr,
                flush=True,
            )
            return 2
        preds_dir = args.output / "predictions"
        preds_dir.mkdir(parents=True, exist_ok=True)
        done_count = sum(1 for n in names if (preds_dir / f"{Path(n).stem}.md").is_file())
        pending = [n for n in names if not (preds_dir / f"{Path(n).stem}.md").is_file()]
        mode_label = "TTS High-Accuracy" if cfg.enable_tts else "Single-Pass Raw"
        print(
            f"[Uzhi-OCR Eval] mode={mode_label} vllm={cfg.vllm_url} "
            f"model={cfg.model_name} total={len(names)} done={done_count} pending={len(pending)}",
            flush=True,
        )
        if not pending:
            return 0

        import httpx

        sem = asyncio.Semaphore(max(1, cfg.vlm_concurrency))
        page_sem = asyncio.Semaphore(max(1, args.concurrency))
        limits = httpx.Limits(max_connections=max(32, cfg.vlm_concurrency * 2))
        t0 = time.monotonic()
        written = 0
        errors: dict[str, str] = {}

        async with httpx.AsyncClient(timeout=cfg.timeout_sec, limits=limits, trust_env=False) as http:
            async def _one(name: str) -> None:
                nonlocal written
                img_path = args.images / name
                out_md = preds_dir / f"{Path(name).stem}.md"
                async with page_sem:
                    try:
                        with Image.open(img_path) as opened:
                            rgb = opened.convert("RGB")
                        try:
                            size_xy, blocks = await client.parse_page_async(rgb, http=http, sem=sem)
                        finally:
                            rgb.close()
                        client._inc_metric("pages_total")
                        artifacts = blocks_to_artifacts([(size_xy, blocks)], include_table_semantics=False)
                        tmp = out_md.with_suffix(".tmp")
                        tmp.write_text(artifacts["md_content"], encoding="utf-8")
                        tmp.replace(out_md)
                        written += 1
                    except Exception as exc:
                        errors[name] = str(exc)
                        print(f"[Uzhi-OCR ERR] {name}: {exc}", flush=True)
                    if (written + len(errors)) % 25 == 0 or (written + len(errors)) == len(pending):
                        el = max(1.0, time.monotonic() - t0)
                        print(
                            f"[Uzhi-OCR Eval] {written + len(errors)}/{len(pending)} written={written} "
                            f"errors={len(errors)} ({(written + len(errors)) / el * 60:.1f} pages/min)",
                            flush=True,
                        )

            await asyncio.gather(*(_one(n) for n in pending))

        summary = {
            "mode": mode_label,
            "tts_enabled": cfg.enable_tts,
            "total": len(names),
            "written": written,
            "errors": errors,
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "metrics": client.get_metrics(),
        }
        (args.output / "eval_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(
            f"\n[Uzhi-OCR Eval] Predictions saved to {preds_dir}. "
            f"Run official OmniDocBench scoring via:\n"
            f"  bash scripts/score_omnidocbench.sh --omnidocbench-dir /path/to/OmniDocBench "
            f"--gt-json {args.gt_json or '/path/to/OmniDocBench/OmniDocBench.json'} "
            f"--predictions-dir {preds_dir}",
            flush=True,
        )
        return 1 if errors else 0
    finally:
        await client.aclose()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    return asyncio.run(_run_eval(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
