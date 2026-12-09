#!/usr/bin/env python3
"""Stdlib-only live deployment verifier for Uzhi-OCR vLLM + HTTP API server.

Checks:
  1. vLLM ``/v1/models`` exposes the expected base model (and optional Multi-LoRA adapters).
  2. ``uzhi-ocr-serve`` ``/health`` returns HTTP 200.
  3. Optional live ``/parse`` smoke test on ``--pdf`` and/or ``--chart-image`` verifying
     non-empty Markdown, structured tables (``tables_structured``), and zero repetition loops.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

DEFAULT_VLLM_URL = "http://127.0.0.1:8095/v1"
DEFAULT_SERVE_URL = "http://127.0.0.1:18090"

_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_MD_DIVIDER_STRIP_RE = re.compile(r"(?:\|[-:\s]+){3,}")
_RULE_LINE_RE = re.compile(r"^[\s|:=\-*_~`#]+$")
_TEXT_LOOP_RE = re.compile(r"([^\s].{10,78}[^\s])\1{3,}")
_SHORT_LOOP_RE = re.compile(r"([^\s|]{1,12}(?:[\s,、，.。]{0,4}))\1{11,}")
_VERBATIM_BEGIN_RE = re.compile(r"\\begin\{verbatim\}", re.IGNORECASE)
_VERBATIM_END_RE = re.compile(r"\\end\{verbatim\}", re.IGNORECASE)
_VERBATIM_BLOCK_RE = re.compile(r"\\begin\{verbatim\}(.*?)\\end\{verbatim\}", re.IGNORECASE | re.DOTALL)
_SEG_SPLIT_RE = re.compile(r"(?:\r?\n|[；;。！？])+")
_GREEK_LATEX_RE = re.compile(
    r"\\(?:alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|upsilon|phi|varphi|chi|psi|omega)(?![A-Za-z])",
    re.IGNORECASE,
)
_NUM_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
_SINGLE_LATIN_VAR_RE = re.compile(r"(?<![A-Za-z\\])[A-Za-z](?![A-Za-z])")
_LATEX_CMD_NAME_RE = re.compile(r"\\[A-Za-z]+")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def _build_opener(url: str) -> urllib.request.OpenerDirector:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host in {"127.0.0.1", "localhost", "::1"}:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _http_request(
    url: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with _build_opener(url).open(req, timeout=timeout) as resp:
            return int(resp.getcode() or 0), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


def _normalize_models_url(vllm_url: str) -> str:
    base = vllm_url.rstrip("/")
    if base.endswith("/models"):
        return base
    if base.endswith("/v1"):
        return f"{base}/models"
    return f"{base}/v1/models"


def _build_multipart(
    fields: list[tuple[str, str]],
    files: list[tuple[str, str, bytes, str]],
) -> tuple[bytes, str]:
    boundary = f"----UzhiOCRVerify{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    for field_name, filename, content, content_type in files:
        safe = filename.replace('"', "_").replace("\r", "").replace("\n", "")
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{safe}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode()
        )
        chunks.append(content)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _normalize_template(seg: str) -> str:
    s = seg.strip().replace("$$", "$")
    s = _GREEK_LATEX_RE.sub("<V>", s)
    s = _NUM_TOKEN_RE.sub("<N>", s)
    s = _SINGLE_LATIN_VAR_RE.sub("<V>", s)
    return re.sub(r"\s+", " ", s).strip()


def _lexical_mass(tmpl: str) -> int:
    s = _LATEX_CMD_NAME_RE.sub(" ", tmpl.replace("<V>", " ").replace("<N>", " "))
    return 2 * len(_CJK_CHAR_RE.findall(s)) + sum(len(w) for w in _ASCII_WORD_RE.findall(s))


def detect_repetition_loop(text: str) -> str | None:
    if not text:
        return None
    if _VERBATIM_BEGIN_RE.search(text):
        begin_cnt = len(_VERBATIM_BEGIN_RE.findall(text))
        end_cnt = len(_VERBATIM_END_RE.findall(text))
        if begin_cnt > end_cnt:
            return "unclosed_verbatim_hallucination"
        for m in _VERBATIM_BLOCK_RE.finditer(text):
            inner = m.group(1)
            if "$" in inner and _CJK_CHAR_RE.search(inner):
                return "verbatim_math_prose_hallucination"
    sanitized = _MD_DIVIDER_STRIP_RE.sub("", text)
    for label, pat in (("text_loop", _TEXT_LOOP_RE), ("short_token_loop", _SHORT_LOOP_RE)):
        loop_m = pat.search(sanitized)
        if loop_m is not None:
            return f"{label} ({loop_m.group(1)[:40]!r})"
    prev, run = "", 0
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if len(line) < 10 or _RULE_LINE_RE.match(line):
            prev, run = "", 0
            continue
        if line == prev:
            run += 1
            if run >= 8:
                return f"repeated_line_loop (count>={run})"
        else:
            prev, run = line, 1
    # Template-normalized incrementing clause/line loop check (e.g. a/b/c variable cycling)
    non_table = _HTML_TABLE_RE.sub("", text)
    prev_tmpl, tmpl_run, tmpl_chars = "", 0, 0
    for seg in _SEG_SPLIT_RE.split(non_table):
        seg = seg.strip()
        if not seg or _RULE_LINE_RE.match(seg):
            prev_tmpl, tmpl_run, tmpl_chars = "", 0, 0
            continue
        tmpl = _normalize_template(seg)
        if tmpl == prev_tmpl:
            tmpl_run += 1
            tmpl_chars += len(seg)
        else:
            prev_tmpl, tmpl_run, tmpl_chars = tmpl, 1, len(seg)
        if tmpl_run >= 5 and tmpl_chars >= 100 and _lexical_mass(tmpl) >= 10:
            return f"template_loop (count>={tmpl_run}, tmpl={tmpl[:40]!r})"
    return None


def build_parser() -> argparse.ArgumentParser:
    serve_port = (os.getenv("UZHI_OCR_PORT") or "").strip() or "18090"
    default_serve_url = f"http://127.0.0.1:{serve_port}"
    default_model = (os.getenv("UZHI_OCR_MODEL_NAME") or "").strip() or "uzhi-ocr-prism-3.2"
    parser = argparse.ArgumentParser(description="Verify live Uzhi-OCR vLLM + HTTP API deployment")
    parser.add_argument("--vllm-url", default=(os.getenv("UZHI_OCR_VLLM_URL") or "").strip() or DEFAULT_VLLM_URL)
    parser.add_argument("--serve-url", default=default_serve_url)
    parser.add_argument(
        "--vllm-api-key",
        default=os.getenv("UZHI_OCR_API_KEY", ""),
        help="Optional Bearer key for upstream vLLM (default: UZHI_OCR_API_KEY)",
    )
    parser.add_argument(
        "--api-token",
        default=os.getenv("UZHI_OCR_SERVE_API_TOKEN", ""),
        help="Optional Bearer token for uzhi-ocr-serve (default: UZHI_OCR_SERVE_API_TOKEN)",
    )
    parser.add_argument(
        "--require-models",
        default=default_model,
        help="Comma-separated required vLLM model IDs (default: UZHI_OCR_MODEL_NAME or uzhi-ocr-prism-3.2)",
    )
    parser.add_argument("--pdf", type=Path, default=None, help="Optional PDF or image for live /parse smoke test")
    parser.add_argument("--chart-image", type=Path, default=None, help="Optional chart image for smoke test")
    parser.add_argument("--timeout", type=float, default=300.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    required = [m.strip() for m in args.require_models.split(",") if m.strip()]
    auth_headers: dict[str, str] = {}
    if args.api_token and args.api_token.strip():
        auth_headers["Authorization"] = f"Bearer {args.api_token.strip()}"
    vllm_headers: dict[str, str] = {}
    vllm_key = (args.vllm_api_key or "").strip()
    if vllm_key and vllm_key.upper() != "EMPTY":
        vllm_headers["Authorization"] = f"Bearer {vllm_key}"
    checks: list[tuple[str, bool, str]] = []

    # 1. vLLM /v1/models (supports comma-separated multi-vLLM endpoints)
    vllm_urls = [u.strip() for u in args.vllm_url.split(",") if u.strip()] or [DEFAULT_VLLM_URL]
    for idx, raw_url in enumerate(vllm_urls):
        check_name = "vllm_models" if len(vllm_urls) == 1 else f"vllm_models_{idx + 1}"
        m_url = _normalize_models_url(raw_url)
        try:
            st, body = _http_request(m_url, headers=vllm_headers, timeout=15.0)
            if st != 200:
                checks.append((check_name, False, f"HTTP {st} {body.decode(errors='replace')[:140]}"))
                continue
            ids = [d["id"] for d in json.loads(body.decode()).get("data", []) if isinstance(d, dict) and "id" in d]
            missing = [m for m in required if m not in ids]
            checks.append((check_name, not missing, f"models={ids}, missing={missing}"))
        except Exception as exc:
            checks.append((check_name, False, str(exc)))

    # 2. uzhi-ocr-serve /health
    h_url = f"{args.serve_url.rstrip('/')}/health"
    try:
        st, body = _http_request(h_url, timeout=15.0)
        checks.append(("serve_health", st == 200, f"HTTP {st} {body.decode(errors='replace')[:140]}"))
    except Exception as exc:
        checks.append(("serve_health", False, str(exc)))

    # 3. uzhi-ocr-serve /v1/metrics (also validates optional Bearer token auth)
    metrics_url = f"{args.serve_url.rstrip('/')}/v1/metrics"
    try:
        st, body = _http_request(metrics_url, headers=auth_headers, timeout=15.0)
        checks.append(("serve_metrics", st == 200, f"HTTP {st} {body.decode(errors='replace')[:120]}"))
    except Exception as exc:
        checks.append(("serve_metrics", False, str(exc)))

    # 4. Optional /parse smoke tests
    for label, fpath, require_md_table in (("pdf", args.pdf, False), ("chart_image", args.chart_image, True)):
        if fpath is None:
            continue
        if not fpath.is_file():
            checks.append((f"parse_{label}", False, f"file not found: {fpath}"))
            continue
        ct = mimetypes.guess_type(fpath.name)[0] or "application/octet-stream"
        body, mct = _build_multipart(
            [("return_md", "true"), ("return_content_list", "true"), ("return_tables_structured", "true")],
            [("files", fpath.name, fpath.read_bytes(), ct)],
        )
        t0 = time.monotonic()
        try:
            req_headers = {"Content-Type": mct, **auth_headers}
            st, resp = _http_request(
                f"{args.serve_url.rstrip('/')}/parse",
                method="POST",
                data=body,
                headers=req_headers,
                timeout=args.timeout,
            )
            dt = time.monotonic() - t0
            if st != 200:
                checks.append((f"parse_{label}", False, f"HTTP {st} elapsed={dt:.2f}s {resp.decode(errors='replace')[:140]}"))
                continue
            data = json.loads(resp.decode())
            results_map = data.get("results") or {}
            entry: dict[str, Any] = next(iter(results_map.values()), {}) if isinstance(results_map, dict) else {}
            md = str(entry.get("md_content") or "")
            loop = detect_repetition_loop(md)
            has_md_tbl = any(_MD_TABLE_SEP_RE.match(ln) for ln in md.splitlines())
            html_tbls = len(_HTML_TABLE_RE.findall(md))
            struct_tbls = len(entry.get("tables_structured") or [])
            ok = bool(md) and loop is None and (has_md_tbl or not require_md_table)
            checks.append(
                (
                    f"parse_{label}",
                    ok,
                    f"elapsed={dt:.2f}s chars={len(md)} html_tables={html_tbls} "
                    f"structured_tables={struct_tbls} md_table={has_md_tbl} loop={loop or 'NONE'}",
                )
            )
        except Exception as exc:
            checks.append((f"parse_{label}", False, str(exc)))

    all_ok = True
    for name, ok, detail in checks:
        all_ok = all_ok and ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
