"""Uzhi-OCR command-line interface: `uzhi-ocr parse` and `uzhi-ocr serve`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from uzhi_ocr import __version__
from uzhi_ocr.client import UzhiOCRClient
from uzhi_ocr.config import DEFAULT_SERVE_PORT, DEFAULT_VLLM_URL, UzhiOCRConfig, env_int, env_str


def _ensure_utf8_stdio() -> None:
    """Avoid UnicodeEncodeError on legacy Windows console encodings (e.g. cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def build_parser(prog: str = "uzhi-ocr") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Uzhi-OCR Document Parsing CLI (by KingdomAI / 优智科技)",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_parse = sub.add_parser("parse", help="Parse a PDF or image file into Markdown + structured JSON")
    p_parse.add_argument("input", type=Path, help="Input PDF or image file")
    p_parse.add_argument("-o", "--output", type=Path, default=Path("./uzhi_ocr_output"), help="Output directory")
    p_parse.add_argument(
        "--vllm-url",
        type=str,
        default=None,
        help=f"OpenAI-compatible vLLM base URL (default: UZHI_OCR_VLLM_URL or {DEFAULT_VLLM_URL})",
    )
    p_parse.add_argument("--model", type=str, default=None, help="Served model name (default: uzhi-ocr-prism-3.2)")
    p_parse.add_argument("--api-key", type=str, default=None, help="Optional vLLM API key (default: UZHI_OCR_API_KEY)")
    p_parse.add_argument(
        "--dpi",
        type=int,
        default=None,
        help="PDF rendering DPI (default: UZHI_OCR_DEFAULT_DPI or 220)",
    )
    tts_group = p_parse.add_mutually_exclusive_group()
    tts_group.add_argument(
        "--enable-tts",
        dest="enable_tts",
        action="store_true",
        default=None,
        help="Enable single-model Test-Time Scaling (high-accuracy preset)",
    )
    tts_group.add_argument(
        "--no-tts",
        dest="enable_tts",
        action="store_false",
        default=None,
        help="Disable Test-Time Scaling (fast single-pass mode)",
    )
    sg_group = p_parse.add_mutually_exclusive_group()
    sg_group.add_argument(
        "--enable-script-guard",
        dest="enable_script_consistency_guard",
        action="store_true",
        default=None,
        help="Enable page-level multilingual script consistency & output hygiene guard (default: on)",
    )
    sg_group.add_argument(
        "--no-script-guard",
        dest="enable_script_consistency_guard",
        action="store_false",
        default=None,
        help="Disable multilingual script consistency guard",
    )
    p_parse.add_argument(
        "--merge-cross-page-tables",
        action="store_true",
        default=False,
        help="Merge adjacent cross-page continued tables with repeated-header deduplication",
    )
    p_parse.add_argument("--chart-lora", type=str, default=None, help="Optional chart Multi-LoRA served name")
    p_parse.add_argument("--diagram-lora", type=str, default=None, help="Optional diagram Multi-LoRA served name")

    p_serve = sub.add_parser("serve", help="Start the Uzhi-OCR HTTP API server")
    p_serve.add_argument("--host", default=env_str("HOST", "0.0.0.0"))
    p_serve.add_argument("--port", type=int, default=env_int("PORT", DEFAULT_SERVE_PORT, min_val=1))
    p_serve.add_argument("--workers", type=int, default=env_int("WORKERS", 1, min_val=1))
    return parser


def main(argv: list[str] | None = None) -> None:
    _ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        import uvicorn

        uvicorn.run("uzhi_ocr.serve.app:create_app", factory=True, host=args.host, port=args.port, workers=args.workers)
        return

    if not args.input.is_file():
        parser.error(f"Input file not found: {args.input}")

    cfg = UzhiOCRConfig()
    if args.vllm_url:
        cfg.vllm_url = args.vllm_url
    if args.model:
        cfg.model_name = args.model
    if args.api_key is not None:
        cfg.api_key = args.api_key
    if args.enable_tts is not None:
        cfg.enable_tts = bool(args.enable_tts)
    if args.enable_script_consistency_guard is not None:
        cfg.enable_script_consistency_guard = bool(args.enable_script_consistency_guard)
    if args.merge_cross_page_tables:
        cfg.enable_merge_cross_page_tables = True
    if args.chart_lora:
        cfg.chart_lora_model = args.chart_lora
        cfg.enable_figure_specialists = True
    if args.diagram_lora:
        cfg.diagram_lora_model = args.diagram_lora
        cfg.enable_figure_specialists = True

    with UzhiOCRClient(cfg) as client:
        result = client.parse_file(args.input, dpi=args.dpi)

    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem
    md_path = args.output / f"{stem}.md"
    cl_path = args.output / f"{stem}_content_list.json"
    mid_path = args.output / f"{stem}_middle.json"

    md_path.write_text(result["md_content"], encoding="utf-8")
    cl_path.write_text(json.dumps(result["content_list"], ensure_ascii=False, indent=2), encoding="utf-8")
    mid_path.write_text(json.dumps(result["middle_json"], ensure_ascii=False, indent=2), encoding="utf-8")
    if "tables_structured" in result:
        ts_path = args.output / f"{stem}_tables_structured.json"
        ts_path.write_text(json.dumps(result["tables_structured"], ensure_ascii=False, indent=2), encoding="utf-8")
    if "merged_tables" in result:
        mt_path = args.output / f"{stem}_merged_tables.json"
        mt_path.write_text(json.dumps(result["merged_tables"], ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[uzhi-ocr] Saved: {md_path} ({len(result['md_content'])} chars, "
        f"{len(result.get('tables_structured') or [])} structured tables)"
    )


if __name__ == "__main__":
    main()
