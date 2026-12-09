"""Uzhi-OCR Stateless FastAPI HTTP Server (canonical `POST /parse`)."""

from __future__ import annotations

import argparse
import hmac
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.responses import JSONResponse
from PIL import UnidentifiedImageError

from uzhi_ocr import __version__
from uzhi_ocr.client import UzhiOCRClient
from uzhi_ocr.config import DEFAULT_SERVE_PORT, UzhiOCRConfig, env_int, env_str

_DEFAULT_RESPONSE_CLASS: type[Response]
try:
    import orjson as _orjson  # noqa: F401
    from fastapi.responses import ORJSONResponse

    _DEFAULT_RESPONSE_CLASS = ORJSONResponse
except Exception:  # pragma: no cover - optional fast JSON serializer
    _DEFAULT_RESPONSE_CLASS = JSONResponse

DEFAULT_MAX_UPLOAD_BYTES = 100 * 1024 * 1024


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    """Stream uploaded file in 1 MiB chunks, failing fast with HTTP 413 before OOM."""
    cap = max(1024, int(max_bytes))
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > cap:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds max_upload_bytes limit ({cap} bytes).",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _verify_inbound_token(
    expected_token: str,
    authorization: str | None,
    x_api_key: str | None,
) -> None:
    """Enforce optional constant-time Bearer / X-API-Key authentication when configured."""
    if not expected_token:
        return
    presented = ""
    if authorization and authorization.strip().lower().startswith("bearer "):
        presented = authorization.strip()[7:].strip()
    elif x_api_key:
        presented = x_api_key.strip()
    if not presented or not hmac.compare_digest(presented.encode("utf-8"), expected_token.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid or missing Uzhi-OCR API token")


def create_app(
    client: UzhiOCRClient | None = None,
    *,
    api_token: str | None = None,
    max_upload_bytes: int | None = None,
) -> FastAPI:
    """Create the stateless Uzhi-OCR FastAPI application."""
    active_client = client or UzhiOCRClient(UzhiOCRConfig())
    serve_token = (api_token if api_token is not None else env_str("SERVE_API_TOKEN", "", strip=True)).strip()
    upload_limit = (
        max(1024, int(max_upload_bytes))
        if max_upload_bytes is not None
        else env_int("MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES, min_val=1024)
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await active_client.aclose()

    app = FastAPI(
        title="Uzhi-OCR Document Parsing API",
        description=(
            "Uzhi-OCR (by KingdomAI / 优智科技) stateless HTTP document parsing API. "
            "Canonical endpoint: POST /parse."
        ),
        version=__version__,
        default_response_class=_DEFAULT_RESPONSE_CLASS,
        lifespan=_lifespan,
    )

    @app.get("/health")
    @app.get("/healthz", include_in_schema=False)
    @app.get("/readyz", include_in_schema=False)
    def healthz() -> dict[str, Any]:
        cfg = active_client.config
        specialists_on = cfg.figure_specialists_active
        return {
            "status": "ok",
            "service": "uzhi-ocr",
            "brand": "Uzhi-OCR",
            "organization": "KingdomAI",
            "version": __version__,
            "model": cfg.model_name,
            "vllm_url": cfg.vllm_url,
            "capabilities": {
                "table_semantics": cfg.enable_table_semantics,
                "merge_cross_page_tables": cfg.enable_merge_cross_page_tables,
                "tts_v31": cfg.enable_tts,
                "figure_specialists": specialists_on,
                "formula_lora": cfg.formula_lora_model or None,
                "table_lora": cfg.table_lora_model or None,
                "text_lora": cfg.text_lora_model or None,
                "layout_lora": cfg.layout_lora_model or None,
                "chart_lora": (cfg.chart_lora_model or None) if specialists_on else None,
                "diagram_lora": (cfg.diagram_lora_model or None) if specialists_on else None,
                "chart_tts_mode": cfg.chart_tts_mode,
                "page_fault_isolation": cfg.enable_page_fault_isolation,
                "loop_retry": cfg.enable_loop_retry,
                "script_consistency_guard": cfg.enable_script_consistency_guard,
                "max_inflight_pages": cfg.effective_max_inflight_pages,
            },
        }

    @app.get("/v1/models")
    def v1_models() -> dict[str, Any]:
        cfg = active_client.config
        models = [{"id": cfg.model_name, "object": "model", "owned_by": "uzhi-ai"}]
        extra_models: list[str] = [
            cfg.formula_lora_model,
            cfg.table_lora_model,
            cfg.text_lora_model,
            cfg.layout_lora_model,
        ]
        if cfg.figure_specialists_active:
            extra_models.extend((cfg.chart_lora_model, cfg.diagram_lora_model))
        for extra in extra_models:
            if extra and all(m["id"] != extra for m in models):
                models.append({"id": extra, "object": "model", "owned_by": "uzhi-ai"})
        return {"object": "list", "data": models}

    @app.get("/v1/metrics")
    def v1_metrics(
        authorization: Annotated[str | None, Header()] = None,
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    ) -> dict[str, Any]:
        _verify_inbound_token(serve_token, authorization, x_api_key)
        return active_client.get_metrics()

    @app.post("/parse")
    @app.post("/file_parse", include_in_schema=False)
    async def parse_documents(
        files: Annotated[list[UploadFile] | None, File()] = None,
        file: Annotated[UploadFile | None, File()] = None,
        return_md: Annotated[bool, Form()] = True,
        return_content_list: Annotated[bool, Form()] = True,
        return_middle_json: Annotated[bool, Form()] = True,
        return_tables_structured: Annotated[bool, Form()] = True,
        merge_cross_page_tables: Annotated[bool | None, Form()] = None,
        dpi: Annotated[int, Form()] = 0,
        authorization: Annotated[str | None, Header()] = None,
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    ) -> dict[str, Any]:
        _verify_inbound_token(serve_token, authorization, x_api_key)
        uploads: list[UploadFile] = []
        if files:
            uploads.extend(files)
        if file is not None:
            uploads.append(file)
        if not uploads:
            raise HTTPException(status_code=400, detail="At least one uploaded file ('file' or 'files') is required")

        use_dpi = dpi if dpi > 0 else active_client.config.default_dpi
        req_options: dict[str, Any] = {}
        if merge_cross_page_tables is not None:
            req_options["merge_cross_page_tables"] = bool(merge_cross_page_tables)

        results: dict[str, Any] = {}
        for idx, uf in enumerate(uploads, start=1):
            fname = uf.filename or "document.pdf"
            stem = Path(fname).stem or "document"
            raw = await _read_upload_bounded(uf, upload_limit)
            if not raw:
                raise HTTPException(status_code=400, detail=f"Uploaded file '{fname}' is empty")
            try:
                if req_options:
                    parsed = await active_client.parse_bytes_async(fname, raw, dpi=use_dpi, options=req_options)
                else:
                    parsed = await active_client.parse_bytes_async(fname, raw, dpi=use_dpi)
            except (ValueError, UnidentifiedImageError) as exc:
                raise HTTPException(status_code=400, detail=f"Invalid document '{fname}': {exc}") from exc
            except Exception as exc:
                if type(exc).__name__ == "PdfiumError":
                    raise HTTPException(status_code=400, detail=f"Invalid PDF '{fname}': {exc}") from exc
                raise
            entry: dict[str, Any] = {}
            if return_md:
                entry["md_content"] = parsed["md_content"]
            if return_content_list:
                entry["content_list"] = parsed["content_list"]
            if return_middle_json:
                entry["middle_json"] = parsed["middle_json"]
            if return_tables_structured and "tables_structured" in parsed:
                entry["tables_structured"] = parsed["tables_structured"]
            if "merged_tables" in parsed:
                entry["merged_tables"] = parsed["merged_tables"]
            if "page_metrics" in parsed:
                entry["page_metrics"] = parsed["page_metrics"]
            key = stem
            if key in results:
                suffix = idx
                while f"{stem}_{suffix}" in results:
                    suffix += 1
                key = f"{stem}_{suffix}"
            results[key] = entry
        return {"backend": "uzhi-ocr", "version": __version__, "results": results}

    return app


def build_serve_parser(prog: str = "uzhi-ocr-serve") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Run the Uzhi-OCR HTTP API Server (by KingdomAI / 优智科技)",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--host", default=env_str("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=env_int("PORT", DEFAULT_SERVE_PORT, min_val=1))
    parser.add_argument("--workers", type=int, default=env_int("WORKERS", 1, min_val=1))
    return parser


def run_cli(argv: list[str] | None = None) -> None:
    import sys

    import uvicorn

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = build_serve_parser()
    args = parser.parse_args(argv)
    uvicorn.run("uzhi_ocr.serve.app:create_app", factory=True, host=args.host, port=args.port, workers=args.workers)
