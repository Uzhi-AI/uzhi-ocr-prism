"""High-throughput async & sync OpenAI-compatible vLLM client for Uzhi-OCR 1.2B.

Features:
- Persistent HTTP/1.1 Keep-Alive connection pooling + 429/5xx backoff retry.
- Bounded-memory streaming PDF rasterization with A0/CAD max-edge cap & deterministic ``PIL.Image.close()``.
- Per-page fault isolation with adaptive downscale retry so one corrupt page never crashes a 500-page PDF.
- Optional single-model Test-Time Scaling v3.1 (Formula multi-scale MBR + Logprob-gated Text zoom).
- Optional zero-regression Multi-LoRA figure specialist routing (``chart`` & ``diagram`` +78 MB adapters).
- Photo-adaptive 4:4:4 JPEG encoding (``off`` | ``auto`` | ``on``).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import httpx
from PIL import Image, ImageStat

from uzhi_ocr.config import DEFAULT_VLLM_URL, UzhiOCRConfig
from uzhi_ocr.protocol import (
    DISCARD_TYPES,
    FIGURE_BLOCK_TYPES,
    FORMULA_BLOCK_TYPES,
    NATIVE_PROMPTS,
    SKIP_RECOG_TYPES,
    BlockLogprobStats,
    LayoutBlock,
    accept_cjk_formula_candidate,
    accept_logprob_text_candidate,
    accept_missed_borderless_table_rescue,
    accept_surgical_table_candidate,
    blocks_to_artifacts,
    compute_table_signature,
    crop_block_image,
    demote_unruled_single_col_prose_table,
    detect_missed_borderless_table_regions,
    format_block_content,
    formula_tts_zoom_crop,
    has_degenerate_loop,
    has_verbatim_hallucination,
    parse_figure_specialist_output,
    parse_layout_output,
    parse_vllm_logprobs,
    repair_chart_json,
    select_chart_mbr_candidate,
    select_mbr_candidate,
    should_accept_loop_retry,
    should_trigger_formula_tts,
    should_trigger_logprob_text_tts,
    should_trigger_surgical_table_tts,
    split_stacked_display_equations,
    truncate_degenerate_loop,
    upscale_crop_for_tts,
    validate_and_repair_mermaid,
)
from uzhi_ocr.script_guard import (
    build_script_faithful_retry_prompt,
    detect_spurious_hangul_leakage,
    evaluate_page_script_guard,
    is_unreadable_sentinel,
    needs_script_consistency_retry,
    strip_residual_markup,
)

Image.MAX_IMAGE_PIXELS = None


def _is_good_closed_table(
    raw_text: str,
    formatted_html: str,
    sig: dict[str, Any] | None,
    lp: BlockLogprobStats | None,
) -> bool:
    """Return True when a table is validly structured, closed, and high-confidence (never overwrite)."""
    if sig is None or not sig.get("valid") or int(sig.get("nonempty_rows", 0)) < 2:
        return False
    html_low = (formatted_html or "").lower()
    if "<table" not in html_low or "</table>" not in html_low:
        return False
    raw_low = (raw_text or "").lower()
    if "<table" in raw_low and "</table>" not in raw_low:
        return False
    return bool(lp is not None and lp.valid and lp.mean_logprob > -0.10)


def _prepare_table_pad24_clahe_crop(
    rgb: Image.Image,
    blk: LayoutBlock,
    *,
    max_edge: int,
    max_pixels: int,
) -> Image.Image:
    """Build a padded, contrast-gated CLAHE rescue crop for broken/empty tables."""
    import cv2
    import numpy as np

    base_crop = crop_block_image(rgb, blk, padding=0.03)

    arr = np.asarray(base_crop.convert("RGB"), dtype=np.uint8)
    enh_crop = base_crop
    if arr.shape[0] >= 16 and arr.shape[1] >= 16:
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_ch = lab[:, :, 0]
        p05, p95 = np.percentile(l_ch, [5, 95])
        l_std = float(np.std(l_ch))
        h, w = l_ch.shape[:2]
        q_meds = [
            float(np.percentile(l_ch[r * h // 2 : (r + 1) * h // 2, c * w // 2 : (c + 1) * w // 2], 80))
            for r in range(2)
            for c in range(2)
        ]
        q_rng = max(q_meds) - min(q_meds)
        if (float(p95) - float(p05)) < 210.0 or l_std < 55.0 or q_rng >= 18.0:
            clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(l_ch)
            enh_arr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            enh_crop = Image.fromarray(enh_arr, mode="RGB")
            _safe_close_image(base_crop)

    resized = _resize_max_edge(enh_crop, max_edge)
    if resized is not enh_crop:
        _safe_close_image(enh_crop)
    capped = _cap_max_pixels(resized, max_pixels)
    if capped is not resized:
        _safe_close_image(resized)
    return capped


def _safe_close_image(image: Image.Image | None) -> None:
    if image is None:
        return
    try:
        image.close()
    except Exception:
        pass


def _is_blank_crop(
    image: Image.Image,
    *,
    std_thresh: float = 1.5,
    min_contrast_span: int = 28,
    min_ink_pixels: int = 6,
) -> bool:
    """Fast blank/uniform crop check without downsampling that could erase thin 1px lines.

    Guards against false-positive blank rejection on sparse tiny-text / hairline-math /
    wide padded crops whose global stddev dips below ``std_thresh`` even though genuine
    dark ink pixels (``>= min_ink_pixels`` at ``>= min_contrast_span`` below peak luma)
    are present.
    """
    gray = image.convert("L")
    try:
        stat = ImageStat.Stat(gray)
        if not stat.stddev or stat.stddev[0] >= std_thresh:
            return False
        extrema = gray.getextrema()
        if isinstance(extrema, tuple) and len(extrema) == 2:
            lo, hi = int(extrema[0]), int(extrema[1])
            if (hi - lo) >= min_contrast_span:
                hist = gray.histogram()
                dark_cutoff = max(0, hi - min_contrast_span)
                dark_px = sum(hist[: dark_cutoff + 1])
                if dark_px >= min_ink_pixels:
                    return False
                light_cutoff = min(255, lo + min_contrast_span)
                light_px = sum(hist[light_cutoff:])
                if light_px >= min_ink_pixels and dark_px > light_px:
                    return False
        return True
    finally:
        _safe_close_image(gray)


is_blank_crop = _is_blank_crop


def _to_rgb_white_bg(image: Image.Image) -> tuple[Image.Image, bool]:
    """Convert any PIL image to RGB, compositing alpha/transparency onto a white canvas."""
    if image.mode == "RGB":
        return image, False
    has_alpha = image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info)
    if has_alpha:
        rgba = image.convert("RGBA")
        try:
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            return bg, True
        finally:
            if rgba is not image:
                _safe_close_image(rgba)
    return image.convert("RGB"), True


def _upscale_low_res_image(
    rgb: Image.Image,
    *,
    target_long_edge: int,
    max_scale: float = 2.5,
    min_short_edge: int = 96,
) -> tuple[Image.Image, bool]:
    """Adaptively LANCZOS-upscale low-resolution screenshots to avoid small-glyph VLM hallucinations.

    High-resolution pages (long_edge >= target_long_edge) and tiny icons (short_edge < min_short_edge)
    are returned untouched with zero extra latency.
    """
    if target_long_edge <= 0:
        return rgb, False
    w, h = rgb.size
    if w <= 0 or h <= 0:
        return rgb, False
    short_edge = min(w, h)
    long_edge = max(w, h)
    if short_edge < max(1, int(min_short_edge)) or long_edge >= int(target_long_edge):
        return rgb, False
    scale = min(max(1.0, float(max_scale)), float(target_long_edge) / float(long_edge))
    if scale < 1.15:
        return rgb, False
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return rgb.resize((new_w, new_h), Image.Resampling.LANCZOS), True


def _resize_max_edge(img: Image.Image, max_edge: int) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if max_edge <= 0 or longest <= max_edge:
        return img
    scale = max_edge / float(longest)
    return img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BICUBIC)


def _cap_max_pixels(img: Image.Image, max_pixels: int) -> Image.Image:
    """2D ViT pixel-budget cap preventing mega-pixel scans from overflowing ViT RoPE & 16K context."""
    w, h = img.size
    if max_pixels <= 0 or (w * h) <= max_pixels:
        return img
    px_scale = (max_pixels / float(w * h)) ** 0.5
    px_w = max(28, int(round(w * px_scale)))
    px_h = max(28, int(round(h * px_scale)))
    return img.resize((px_w, px_h), Image.Resampling.LANCZOS)


def _downscale_for_retry(image: Image.Image, *, max_side: int = 1600) -> Image.Image:
    """Return a standalone RGB copy capped at ``max_side`` with safe aspect ratio for page fault recovery."""
    rgb = image.convert("RGB")
    owned: list[Image.Image] = [rgb] if rgb is not image else []
    try:
        w, h = rgb.size
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid image dimensions: {w}x{h}")
        cap = max(256, int(max_side))
        cur = rgb
        if max(w, h) / float(max(1, min(w, h))) > 20.0:
            nw = w if w >= h else int(round(h / 20.0)) + 1
            nh = h if h >= w else int(round(w / 20.0)) + 1
            padded = Image.new("RGB", (nw, nh), (255, 255, 255))
            padded.paste(cur, ((nw - w) // 2, (nh - h) // 2))
            owned.append(padded)
            cur = padded
            w, h = cur.size
        longest = max(w, h)
        if longest > cap:
            scale = cap / float(longest)
            resized = cur.resize(
                (max(28, int(round(w * scale))), max(28, int(round(h * scale)))),
                Image.Resampling.BICUBIC,
            )
            owned.append(resized)
            cur = resized
        if cur is image:
            cur = cur.copy()
        else:
            owned.remove(cur)
        return cur
    finally:
        for tmp in owned:
            _safe_close_image(tmp)


def _image_to_data_url(
    img: Image.Image,
    *,
    image_format: str = "png",
    png_compress_level: int = 1,
    jpeg_quality: int = 95,
    fast_image_jpeg: str = "off",
    fast_image_jpeg_min_pixels: int = 1_500_000,
    fast_image_jpeg_png_bytes_thresh: int = 1_500_000,
) -> str:
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    owned_rgb = rgb is not img
    try:
        fmt = (image_format or "png").strip().lower()
        fast_mode = (fast_image_jpeg or "off").strip().lower()
        force_jpeg = fmt in {"jpg", "jpeg"} or fast_mode in {"on", "true", "1", "yes", "always"}
        adaptive_jpeg = (not force_jpeg) and fast_mode in {"auto", "adaptive"}

        buf = io.BytesIO()
        if force_jpeg:
            rgb.save(buf, format="JPEG", quality=jpeg_quality, subsampling=0)
            raw_bytes = buf.getvalue()
            mime = "image/jpeg"
        else:
            rgb.save(buf, format="PNG", compress_level=png_compress_level)
            raw_bytes = buf.getvalue()
            mime = "image/png"
            if (
                adaptive_jpeg
                and (rgb.width * rgb.height) >= max(1, fast_image_jpeg_min_pixels)
                and len(raw_bytes) >= max(1, fast_image_jpeg_png_bytes_thresh)
            ):
                jbuf = io.BytesIO()
                rgb.save(jbuf, format="JPEG", quality=jpeg_quality, subsampling=0)
                jbytes = jbuf.getvalue()
                if len(jbytes) < int(len(raw_bytes) * 0.70):
                    raw_bytes = jbytes
                    mime = "image/jpeg"
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return f"data:{mime};base64,{b64}"
    finally:
        if owned_rgb:
            _safe_close_image(rgb)


_PDFIUM_LOCK = threading.Lock()


def _is_pdf_payload(filename: str, raw_bytes: bytes) -> bool:
    return Path(filename or "page.png").suffix.lower() == ".pdf" or raw_bytes[:4] == b"%PDF"


def _render_pdfium_page_unlocked(
    doc: Any,
    page_idx: int,
    *,
    zoom: float,
    max_render_edge: int,
) -> Image.Image:
    """Render a single PDF page via pypdfium2 into a detached RGB PIL Image.

    Caller must hold ``_PDFIUM_LOCK`` because PDFium is not thread-safe.
    """
    page = doc[page_idx]
    try:
        eff_zoom = zoom
        width_pt, height_pt = page.get_size()
        if max_render_edge > 0:
            max_dim = max(float(width_pt), float(height_pt))
            if max_dim > 0.0 and max_dim * eff_zoom > max_render_edge:
                eff_zoom = max_render_edge / max_dim
        bitmap = page.render(scale=eff_zoom)
        try:
            pil_img = bitmap.to_pil()
            rgb = pil_img.convert("RGB")
            if rgb is pil_img:
                rgb = pil_img.copy()
            _safe_close_image(pil_img)
            return rgb
        finally:
            bitmap.close()
    finally:
        page.close()


def load_document_images(
    filename: str,
    raw_bytes: bytes,
    *,
    dpi: int = 220,
    max_pages: int = 2000,
    max_render_edge: int = 4096,
) -> list[Image.Image]:
    """Load a PDF or single image bytes into a list of RGB PIL Images (with A0/CAD max-edge protection)."""
    if _is_pdf_payload(filename, raw_bytes):
        import pypdfium2 as pdfium

        with _PDFIUM_LOCK:
            doc = pdfium.PdfDocument(raw_bytes)
            pages: list[Image.Image] = []
            try:
                page_count = len(doc)
                if page_count > max_pages:
                    raise ValueError(f"PDF page count {page_count} exceeds max_pages={max_pages}")
                zoom = dpi / 72.0
                for p_idx in range(page_count):
                    pages.append(
                        _render_pdfium_page_unlocked(
                            doc,
                            p_idx,
                            zoom=zoom,
                            max_render_edge=max_render_edge,
                        )
                    )
                return pages
            except Exception:
                for page_img in pages:
                    _safe_close_image(page_img)
                raise
            finally:
                doc.close()

    with Image.open(io.BytesIO(raw_bytes)) as opened:
        rgb, owned = _to_rgb_white_bg(opened)
        return [rgb if owned else rgb.copy()]


def _make_page_error_result(
    page_idx: int,
    w: int,
    h: int,
    exc: Exception,
    *,
    elapsed_ms: float,
    retried: bool = True,
) -> tuple[tuple[int, int], list[LayoutBlock], dict[str, Any]]:
    err_summary = f"{type(exc).__name__}: {str(exc)[:300]}"
    err_block = LayoutBlock(
        block_type="text",
        bbox_norm=(0.0, 0.0, 1.0, 1.0),
        angle=0,
        content=f"[Uzhi-OCR Page {page_idx + 1} Error: {err_summary}]",
    )
    stats = {
        "page_idx": page_idx,
        "status": "error",
        "width": int(w),
        "height": int(h),
        "error": err_summary,
        "blocks_total": 1,
        "retried": retried,
        "elapsed_ms": round(elapsed_ms, 1),
    }
    return (w, h), [err_block], stats


def _parse_vllm_urls(raw: str) -> list[str]:
    urls: list[str] = []
    for part in str(raw or "").split(","):
        u = part.strip().rstrip("/")
        if not u:
            continue
        if not u.endswith("/v1"):
            u = f"{u}/v1"
        if u not in urls:
            urls.append(u)
    return urls or [DEFAULT_VLLM_URL]


class UzhiOCRClient:
    """Production-ready Uzhi-OCR two-stage vLLM client (sync & async)."""

    def __init__(
        self,
        config: UzhiOCRConfig | None = None,
        *,
        call_vlm_override: Callable[[Image.Image, str, int], str] | None = None,
    ) -> None:
        self.config = config or UzhiOCRConfig()
        self._call_vlm_override = call_vlm_override
        self._base_urls = _parse_vllm_urls(self.config.vllm_url)
        self._base_url = self._base_urls[0]
        self._specialist_urls = (
            _parse_vllm_urls(self.config.specialist_vllm_url)
            if (self.config.specialist_vllm_url or "").strip()
            else list(self._base_urls)
        )
        self._channel_pools: dict[str, list[str]] = {
            "formula": _parse_vllm_urls(self.config.formula_vllm_url) if self.config.formula_vllm_url else list(self._base_urls),
            "table": _parse_vllm_urls(self.config.table_vllm_url) if self.config.table_vllm_url else list(self._base_urls),
            "text": _parse_vllm_urls(self.config.text_vllm_url) if self.config.text_vllm_url else list(self._base_urls),
            "layout": _parse_vllm_urls(self.config.layout_vllm_url) if self.config.layout_vllm_url else list(self._base_urls),
        }
        self._rr_lock = threading.Lock()
        self._rr_idx = 0
        self._specialist_rr_idx = 0
        self._channel_rr_idx: dict[str, int] = {"formula": 0, "table": 0, "text": 0, "layout": 0}

        pool_conns = max(64, self.config.vlm_concurrency * 2)
        keepalive_conns = min(pool_conns, max(32, self.config.vlm_concurrency * 2))
        self._limits = httpx.Limits(
            max_connections=pool_conns,
            max_keepalive_connections=keepalive_conns,
            keepalive_expiry=max(5.0, float(self.config.http_keepalive_expiry)),
        )
        t_read = max(1.0, float(self.config.timeout_sec))
        self._timeout = httpx.Timeout(
            connect=min(10.0, t_read),
            read=t_read,
            write=min(30.0, t_read),
            pool=min(30.0, t_read),
        )
        self._cpu_pool = ThreadPoolExecutor(
            max_workers=max(2, self.config.cpu_workers),
            thread_name_prefix="uzhi-ocr-cpu",
        )
        self._async_lock = threading.Lock()
        self._loop_state: dict[int, tuple[httpx.AsyncClient, asyncio.Semaphore, asyncio.AbstractEventLoop]] = {}
        self._metrics_lock = threading.Lock()
        self._metrics: Counter[str] = Counter()

    def _inc_metric(self, key: str, delta: int = 1) -> None:
        with self._metrics_lock:
            self._metrics[key] += delta

    def get_metrics(self) -> dict[str, Any]:
        with self._metrics_lock:
            counters = dict(self._metrics)
        specialists_on = self.config.figure_specialists_active
        return {
            "model_name": self.config.model_name,
            "vllm_endpoints": len(self._base_urls),
            "specialist_vllm_endpoints": len(self._specialist_urls),
            "figure_specialists_active": specialists_on,
            "formula_lora_model": self.config.formula_lora_model or None,
            "table_lora_model": self.config.table_lora_model or None,
            "text_lora_model": self.config.text_lora_model or None,
            "layout_lora_model": self.config.layout_lora_model or None,
            "chart_lora_model": (self.config.chart_lora_model or None) if specialists_on else None,
            "diagram_lora_model": (self.config.diagram_lora_model or None) if specialists_on else None,
            "chart_tts_mode": self.config.chart_tts_mode,
            "stage2_table_max_pixels": self.config.stage2_table_max_pixels,
            "enable_tts": self.config.enable_tts,
            "enable_table_semantics": self.config.enable_table_semantics,
            "enable_page_fault_isolation": self.config.enable_page_fault_isolation,
            "enable_script_consistency_guard": self.config.enable_script_consistency_guard,
            "enable_borderless_table_rescue": self.config.enable_borderless_table_rescue,
            "enable_merge_cross_page_tables": self.config.enable_merge_cross_page_tables,
            "vlm_concurrency": self.config.vlm_concurrency,
            "max_inflight_pages": self.config.effective_max_inflight_pages,
            "max_render_edge": self.config.max_render_edge,
            "default_dpi": self.config.default_dpi,
            "min_image_long_edge": self.config.min_image_long_edge,
            "fast_image_jpeg": self.config.fast_image_jpeg,
            "max_tokens_formula": self.config.max_tokens_formula,
            "formula_repetition_penalty": self.config.formula_repetition_penalty,
            "loop_retry_repetition_penalty": self.config.loop_retry_repetition_penalty,
            "http_max_connections": self._limits.max_connections,
            "http_max_keepalive_connections": self._limits.max_keepalive_connections,
            "http_keepalive_expiry": self._limits.keepalive_expiry,
            "counters": counters,
        }

    def _get_async_resources(self) -> tuple[httpx.AsyncClient, asyncio.Semaphore]:
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        with self._async_lock:
            stale_ids = [lid for lid, (_, _, lp) in self._loop_state.items() if lid != loop_id and lp.is_closed()]
            for lid in stale_ids:
                self._loop_state.pop(lid, None)
            state = self._loop_state.get(loop_id)
            if state is None or state[0].is_closed:
                client = httpx.AsyncClient(timeout=self._timeout, limits=self._limits, trust_env=False)
                sem = asyncio.Semaphore(max(1, self.config.vlm_concurrency))
                state = (client, sem, loop)
                self._loop_state[loop_id] = state
            return state[0], state[1]

    async def _aclose_current_loop_client(self) -> None:
        """Close and evict only the httpx.AsyncClient bound to the currently running event loop."""
        loop_id = id(asyncio.get_running_loop())
        with self._async_lock:
            state = self._loop_state.pop(loop_id, None)
        if state is not None and not state[0].is_closed:
            await state[0].aclose()

    async def aclose(self) -> None:
        with self._async_lock:
            states = list(self._loop_state.values())
            self._loop_state.clear()
        for client, _, _ in states:
            if not client.is_closed:
                await client.aclose()
        self.close()

    def close(self) -> None:
        self._cpu_pool.shutdown(wait=False)

    def __enter__(self) -> UzhiOCRClient:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    async def __aenter__(self) -> UzhiOCRClient:
        return self

    async def __aexit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        await self.aclose()

    def _build_payload(
        self,
        img: Image.Image,
        prompt: str,
        *,
        max_tokens: int,
        model_override: str | None = None,
        temperature_override: float | None = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        request_logprobs: bool = False,
    ) -> dict[str, Any]:
        data_url = _image_to_data_url(
            img,
            image_format=self.config.image_format,
            png_compress_level=self.config.png_compress_level,
            jpeg_quality=self.config.jpeg_quality,
            fast_image_jpeg=self.config.fast_image_jpeg,
            fast_image_jpeg_min_pixels=self.config.fast_image_jpeg_min_pixels,
            fast_image_jpeg_png_bytes_thresh=self.config.fast_image_jpeg_png_bytes_thresh,
        )
        payload: dict[str, Any] = {
            "model": model_override or self.config.model_name,
            "temperature": self.config.temperature if temperature_override is None else float(temperature_override),
            "max_tokens": max_tokens,
            # Explicitly pass repetition_penalty to avoid silent server-side overrides
            "repetition_penalty": float(repetition_penalty),
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
        }
        if presence_penalty:
            payload["presence_penalty"] = presence_penalty
        if frequency_penalty:
            payload["frequency_penalty"] = frequency_penalty
        if request_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 1
        return payload

    async def _call_vlm_detailed_async(
        self,
        http: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        img: Image.Image,
        prompt: str,
        *,
        max_tokens: int,
        model_override: str | None = None,
        use_specialist_pool: bool = False,
        channel_pool: str | None = None,
        temperature_override: float | None = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        request_logprobs: bool = False,
    ) -> tuple[str, BlockLogprobStats, str]:
        if self._call_vlm_override is not None:
            txt = await asyncio.to_thread(self._call_vlm_override, img, prompt, max_tokens)
            return txt, BlockLogprobStats(), "stop"

        loop = asyncio.get_running_loop()
        payload = await loop.run_in_executor(
            self._cpu_pool,
            lambda: self._build_payload(
                img,
                prompt,
                max_tokens=max_tokens,
                model_override=model_override,
                temperature_override=temperature_override,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                repetition_penalty=repetition_penalty,
                request_logprobs=request_logprobs,
            ),
        )
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        is_specialist = bool(
            use_specialist_pool
            and model_override
            and model_override.strip().lower() != self.config.model_name.strip().lower()
        )
        if is_specialist:
            pool = self._specialist_urls
        elif channel_pool and channel_pool in self._channel_pools:
            pool = self._channel_pools[channel_pool]
        else:
            pool = self._base_urls
        with self._rr_lock:
            if is_specialist:
                start_idx = self._specialist_rr_idx
                self._specialist_rr_idx = (self._specialist_rr_idx + 1) % len(pool)
            elif channel_pool and channel_pool in self._channel_rr_idx:
                start_idx = self._channel_rr_idx[channel_pool]
                self._channel_rr_idx[channel_pool] = (start_idx + 1) % len(pool)
            else:
                start_idx = self._rr_idx
                self._rr_idx = (self._rr_idx + 1) % len(pool)
        backoff = max(0.2, float(self.config.vlm_retry_backoff_sec))

        last_exc: Exception | None = None
        for attempt in range(3):
            url = f"{pool[(start_idx + attempt) % len(pool)]}/chat/completions"
            try:
                async with sem:
                    resp = await http.post(url, content=body, headers=headers)
                if resp.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                    self._inc_metric("vlm_http_retries")
                    await asyncio.sleep(backoff * (attempt + 1))
                    continue
                resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]
                text = str(choice["message"].get("content") or "")
                finish_reason = str(choice.get("finish_reason") or "stop")
                lp = parse_vllm_logprobs(choice) if request_logprobs else BlockLogprobStats()
                return text, lp, finish_reason
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < 2:
                    self._inc_metric("vlm_transport_retries")
                    await asyncio.sleep(backoff * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"vLLM request failed after retries: {last_exc}")

    async def _call_vlm_with_lp_async(
        self,
        http: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        img: Image.Image,
        prompt: str,
        *,
        max_tokens: int,
        model_override: str | None = None,
        use_specialist_pool: bool = False,
        channel_pool: str | None = None,
        temperature_override: float | None = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        request_logprobs: bool = False,
    ) -> tuple[str, BlockLogprobStats]:
        text, lp, _ = await self._call_vlm_detailed_async(
            http,
            sem,
            img,
            prompt,
            max_tokens=max_tokens,
            model_override=model_override,
            use_specialist_pool=use_specialist_pool,
            channel_pool=channel_pool,
            temperature_override=temperature_override,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            repetition_penalty=repetition_penalty,
            request_logprobs=request_logprobs,
        )
        return text, lp

    async def _call_vlm_async(
        self,
        http: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        img: Image.Image,
        prompt: str,
        *,
        max_tokens: int,
        model_override: str | None = None,
        use_specialist_pool: bool = False,
        channel_pool: str | None = None,
        temperature_override: float | None = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
    ) -> str:
        text, _ = await self._call_vlm_with_lp_async(
            http,
            sem,
            img,
            prompt,
            max_tokens=max_tokens,
            model_override=model_override,
            use_specialist_pool=use_specialist_pool,
            channel_pool=channel_pool,
            temperature_override=temperature_override,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            repetition_penalty=repetition_penalty,
            request_logprobs=False,
        )
        return text

    async def _recognize_figure_specialist_async(
        self,
        http: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        crop: Image.Image,
        blk: LayoutBlock,
        *,
        page_area: int,
    ) -> LayoutBlock:
        cw, ch = crop.size
        area_ratio = (cw * ch) / float(max(1, page_area))
        if min(cw, ch) < self.config.figure_min_edge or area_ratio < self.config.figure_min_area_ratio:
            self._inc_metric("skipped_tiny_figures")
            return blk

        resized = _resize_max_edge(crop, self.config.stage2_figure_max_edge)
        owned_resized = resized is not crop
        try:
            chart_mdl = self.config.chart_lora_model
            diag_mdl = self.config.diagram_lora_model

            if chart_mdl:
                self._inc_metric("figure_chart_routed")
                tts_mode = self.config.chart_tts_mode

                async def _chart_call(view_img: Image.Image) -> tuple[str, str]:
                    r, _, fr = await self._call_vlm_detailed_async(
                        http,
                        sem,
                        view_img,
                        NATIVE_PROMPTS["chart"],
                        max_tokens=self.config.max_tokens_figure,
                        model_override=chart_mdl,
                        use_specialist_pool=True,
                        temperature_override=0.0,
                        repetition_penalty=1.0 if tts_mode != "off" else 1.05,
                    )
                    if tts_mode != "off" and (has_degenerate_loop(r, "text") or fr == "length"):
                        self._inc_metric("figure_chart_heal_retries")
                        r, _, fr = await self._call_vlm_detailed_async(
                            http,
                            sem,
                            view_img,
                            NATIVE_PROMPTS["chart"],
                            max_tokens=self.config.max_tokens_figure,
                            model_override=chart_mdl,
                            use_specialist_pool=True,
                            temperature_override=0.0,
                            presence_penalty=0.35,
                            frequency_penalty=0.12,
                        )
                    return (repair_chart_json(r) if tts_mode != "off" else r), fr

                if tts_mode == "mbr5_det" and self._call_vlm_override is None:
                    loop = asyncio.get_running_loop()
                    orig_longest = max(crop.size)

                    def _make_chart_view(max_side: int, min_upscale: int) -> Image.Image:
                        im = crop.convert("RGB")
                        vw, vh = im.size
                        vlong = max(vw, vh)
                        if min_upscale > 0 and vlong < min_upscale:
                            sc = min_upscale / float(max(1, vlong))
                            im = im.resize((max(32, int(vw * sc)), max(32, int(vh * sc))), Image.Resampling.LANCZOS)
                            vw, vh = im.size
                            vlong = max(vw, vh)
                        if max_side > 0 and vlong > max_side:
                            sc = max_side / float(vlong)
                            im = im.resize((max(32, int(vw * sc)), max(32, int(vh * sc))), Image.Resampling.LANCZOS)
                        return im

                    v_base = await loop.run_in_executor(self._cpu_pool, lambda: _make_chart_view(1280, 0))
                    v_hi1536 = await loop.run_in_executor(self._cpu_pool, lambda: _make_chart_view(1536, 960))
                    v_mid1024 = await loop.run_in_executor(self._cpu_pool, lambda: _make_chart_view(1024, 0))
                    v_hi1792 = await loop.run_in_executor(self._cpu_pool, lambda: _make_chart_view(1792, 1152))
                    try:
                        cands = await asyncio.gather(
                            _chart_call(v_base),
                            _chart_call(v_hi1536),
                            _chart_call(v_mid1024),
                            _chart_call(v_hi1792),
                        )
                        raw = select_chart_mbr_candidate(
                            [
                                ("base1280", cands[0][0], cands[0][1]),
                                ("hires1536", cands[1][0], cands[1][1]),
                                ("mid1024", cands[2][0], cands[2][1]),
                                ("hires1792", cands[3][0], cands[3][1]),
                            ],
                            orig_longest=orig_longest,
                        )
                    finally:
                        for v_im in (v_base, v_hi1536, v_mid1024, v_hi1792):
                            _safe_close_image(v_im)
                else:
                    raw, _ = await _chart_call(resized)
                md, meta = parse_figure_specialist_output(raw, specialist="chart")
                # If chart specialist flags a diagram/flowchart and diagram specialist is mounted, refine via diagram LoRA
                if diag_mdl and meta and meta.get("chart_type") == "diagram" and not meta.get("mermaid"):
                    self._inc_metric("figure_diagram_routed")
                    raw_d = await self._call_vlm_async(
                        http,
                        sem,
                        resized,
                        NATIVE_PROMPTS["diagram"],
                        max_tokens=self.config.max_tokens_figure,
                        model_override=diag_mdl,
                        use_specialist_pool=True,
                        repetition_penalty=1.15,
                    )
                    md_d, meta_d = parse_figure_specialist_output(raw_d, specialist="diagram")
                    if md_d:
                        if meta_d is not None and isinstance(meta_d.get("mermaid"), str) and meta_d["mermaid"].strip():
                            fixed_m, m_rep = validate_and_repair_mermaid(meta_d["mermaid"])
                            if m_rep:
                                meta_d["mermaid"] = fixed_m
                                meta_d["mermaid_repaired"] = True
                                self._inc_metric("mermaid_repaired")
                        md, meta = md_d, meta_d
                return LayoutBlock(
                    block_type=blk.block_type,
                    bbox_norm=blk.bbox_norm,
                    angle=blk.angle,
                    content=md,
                    polygon_norm=blk.polygon_norm,
                    figure_understanding=meta,
                )

            if diag_mdl:
                self._inc_metric("figure_diagram_routed")
                raw_d = await self._call_vlm_async(
                    http,
                    sem,
                    resized,
                    NATIVE_PROMPTS["diagram"],
                    max_tokens=self.config.max_tokens_figure,
                    model_override=diag_mdl,
                    use_specialist_pool=True,
                    repetition_penalty=1.15,
                )
                md_d, meta_d = parse_figure_specialist_output(raw_d, specialist="diagram")
                if meta_d is not None and isinstance(meta_d.get("mermaid"), str) and meta_d["mermaid"].strip():
                    fixed_m, m_rep = validate_and_repair_mermaid(meta_d["mermaid"])
                    if m_rep:
                        meta_d["mermaid"] = fixed_m
                        meta_d["mermaid_repaired"] = True
                        self._inc_metric("mermaid_repaired")
                return LayoutBlock(
                    block_type=blk.block_type,
                    bbox_norm=blk.bbox_norm,
                    angle=blk.angle,
                    content=md_d,
                    polygon_norm=blk.polygon_norm,
                    figure_understanding=meta_d,
                )
            return blk
        finally:
            if owned_resized:
                _safe_close_image(resized)

    async def _recover_degenerate_block_async(
        self,
        http: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        work_img: Image.Image,
        prompt: str,
        block_type: str,
        raw: str,
        orig_lp: BlockLogprobStats,
        finish_reason: str,
        *,
        max_tok: int,
        first_max_tok: int,
        pp: float,
        fp: float,
        want_lp: bool,
        is_formula: bool,
        is_table: bool,
        is_text: bool,
        is_narrow_strip: bool,
        model_override: str | None = None,
        channel_pool: str | None = None,
    ) -> tuple[str, BlockLogprobStats]:
        """Progressive anti-repetition retry + deterministic loop-tail truncation recovery."""
        orig_has_loop = has_degenerate_loop(raw, block_type)
        orig_has_verbatim = has_verbatim_hallucination(raw, block_type)
        orig_has_box_leak = (not is_table) and ("<box:" in raw)
        orig_hit_length = finish_reason == "length"
        if not (orig_has_loop or orig_has_verbatim or orig_has_box_leak or orig_hit_length):
            return raw, orig_lp

        # If a narrow-strip fast-fail budget truncated a legitimately dense non-looping strip, expand once.
        if (
            is_text
            and is_narrow_strip
            and orig_hit_length
            and not orig_has_loop
            and not orig_has_verbatim
            and first_max_tok < max_tok
        ):
            self._inc_metric("loop_retries_total")
            expanded, exp_lp, exp_fr = await self._call_vlm_detailed_async(
                http,
                sem,
                work_img,
                prompt,
                max_tokens=max_tok,
                model_override=model_override,
                channel_pool=channel_pool,
                presence_penalty=pp,
                frequency_penalty=fp,
                repetition_penalty=1.0,
                request_logprobs=want_lp,
            )
            if expanded.strip() and not has_degenerate_loop(expanded, block_type):
                raw, orig_lp, finish_reason = expanded, exp_lp, exp_fr
                orig_has_loop = has_degenerate_loop(raw, block_type)
                orig_has_verbatim = has_verbatim_hallucination(raw, block_type)
                orig_hit_length = finish_reason == "length"
                if not (orig_has_loop or orig_has_verbatim or orig_hit_length):
                    return raw, orig_lp

        base_rp = max(1.02, float(self.config.loop_retry_repetition_penalty))
        step2_rp = max(1.15, round(base_rp + 0.07, 4))
        step3_rp = max(1.22, round(step2_rp + 0.07, 4))

        if is_table:
            schedule: list[tuple[float, float, float, int, bool]] = [
                (max(1.12, base_rp), fp, 0.0, max_tok, False),
                (step2_rp, max(fp, 0.02), 0.1, max_tok, False),
                (step3_rp, max(fp, 0.03), 0.1, max_tok, False),
            ]
        else:
            if is_formula:
                mt1 = min(max_tok, max(256, int(max_tok * 0.75)))
                mt2 = min(mt1, max(256, int(max_tok * 0.50)))
            elif orig_has_loop or orig_has_verbatim:
                mt1 = min(max_tok, 512 if is_narrow_strip else 1024)
                mt2 = min(mt1, 512 if is_narrow_strip else 768)
            else:
                mt1 = max_tok
                mt2 = max_tok
            can_zoom = self._call_vlm_override is None
            use_zoom1 = can_zoom and (orig_has_verbatim or is_narrow_strip)
            use_zoom2 = can_zoom and (orig_has_verbatim or min(work_img.size) <= 96)
            schedule = [
                (base_rp, max(fp, 0.15), 0.0, mt1, use_zoom1),
                (step2_rp, max(fp, 0.25), 0.1, mt2, use_zoom2),
                (step3_rp, max(fp, 0.30), 0.1, mt2, use_zoom2),
            ]

        retry_zoom_crop: Image.Image | None = None
        accepted_by_retry = False
        try:
            for rp_step, fp_step, temp_step, mt_step, use_zoom in schedule[: self.config.loop_retry_max_attempts]:
                self._inc_metric("loop_retries_total")
                retry_img = work_img
                if use_zoom:
                    if retry_zoom_crop is None:
                        loop = asyncio.get_running_loop()
                        retry_zoom_crop = await loop.run_in_executor(
                            self._cpu_pool,
                            lambda: upscale_crop_for_tts(work_img, scale=1.75, max_edge=2048, sharpness=1.10),
                        )
                    retry_img = retry_zoom_crop
                retry, retry_lp, retry_fr = await self._call_vlm_detailed_async(
                    http,
                    sem,
                    retry_img,
                    prompt,
                    max_tokens=mt_step,
                    model_override=model_override,
                    channel_pool=channel_pool,
                    temperature_override=temp_step,
                    presence_penalty=pp,
                    frequency_penalty=fp_step,
                    repetition_penalty=rp_step,
                    request_logprobs=want_lp,
                )
                if orig_has_loop or orig_has_verbatim:
                    if should_accept_loop_retry(raw, retry, block_type) and not has_verbatim_hallucination(
                        retry, block_type
                    ):
                        raw, orig_lp = retry, retry_lp
                        accepted_by_retry = True
                        break
                elif (
                    retry.strip()
                    and not has_degenerate_loop(retry, block_type)
                    and retry_fr != "length"
                    and (is_formula or is_table or len(retry.strip()) >= int(len(raw.strip()) * 0.50))
                ):
                    raw, orig_lp = retry, retry_lp
                    accepted_by_retry = True
                    break
        finally:
            _safe_close_image(retry_zoom_crop)

        if (
            not accepted_by_retry
            and not is_table
            and (has_degenerate_loop(raw, block_type) or has_verbatim_hallucination(raw, block_type))
        ):
            cleaned = truncate_degenerate_loop(raw, block_type)
            if cleaned != raw:
                self._inc_metric("loop_truncations_total")
                raw = cleaned
        return raw, orig_lp

    def _resolve_options(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        """Resolve per-request overrides without mutating shared config."""
        cfg = self.config
        opts = options or {}
        return {
            "enable_table_reread": bool(opts["enable_table_reread"])
            if "enable_table_reread" in opts
            else cfg.enable_table_reread,
            "enable_borderless_table_rescue": bool(opts["enable_borderless_table_rescue"])
            if "enable_borderless_table_rescue" in opts
            else cfg.enable_borderless_table_rescue,
            "merge_cross_page_tables": bool(opts["merge_cross_page_tables"])
            if "merge_cross_page_tables" in opts
            else cfg.enable_merge_cross_page_tables,
        }

    def _attach_doc_artifacts(
        self,
        artifacts: dict[str, Any],
        pages_blocks: list[tuple[tuple[int, int], list[LayoutBlock]]],
        eff: dict[str, Any],
    ) -> dict[str, Any]:
        if eff["merge_cross_page_tables"]:
            from uzhi_ocr.table_semantics import merge_cross_page_tables

            page_table_records: list[dict[str, Any]] = []
            for p_idx, (_, blks) in enumerate(pages_blocks, start=1):
                for b_idx, b in enumerate(blks):
                    if b.block_type == "table" and "<table" in (b.content or "").lower():
                        has_lead = any(
                            ob.block_type not in DISCARD_TYPES and ob.block_type != "table"
                            for ob in blks[:b_idx]
                        )
                        has_trail = any(
                            ob.block_type not in DISCARD_TYPES and ob.block_type != "table"
                            for ob in blks[b_idx + 1 :]
                        )
                        page_table_records.append(
                            {
                                "page": p_idx,
                                "html": b.content,
                                "bbox": list(b.bbox_norm),
                                "has_leading_blocks": has_lead,
                                "has_trailing_blocks": has_trail,
                            }
                        )
            artifacts["merged_tables"] = merge_cross_page_tables(page_table_records)
        return artifacts

    def _crop_block_for_stage2(
        self,
        rgb: Image.Image,
        blk: LayoutBlock,
        *,
        padding: float = 0.0,
    ) -> Image.Image:
        """Crop a Stage-1 block from the high-resolution page image."""
        if blk.block_type in FORMULA_BLOCK_TYPES and padding <= 0.0:
            w, h = rgb.size
            x0, y0, x1, y1 = blk.bbox_norm
            bw_px = max(1.0, (x1 - x0) * w)
            bh_px = max(1.0, (y1 - y0) * h)
            eq_pad_x = max(6, min(22, int(round(bw_px * 0.020))))
            eq_pad_y = max(6, min(22, int(round(bh_px * 0.012))))
            return crop_block_image(rgb, blk, padding=0.0, pad_x_px=eq_pad_x, pad_y_px=eq_pad_y)
        return crop_block_image(rgb, blk, padding=padding)

    async def _recognize_block_async(
        self,
        http: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        rgb: Image.Image,
        blk: LayoutBlock,
        *,
        eff: dict[str, Any] | None = None,
    ) -> LayoutBlock:
        eff_opts = eff if eff is not None else self._resolve_options(None)
        if blk.block_type in DISCARD_TYPES:
            return blk
        is_figure = blk.block_type in FIGURE_BLOCK_TYPES
        if is_figure and not self.config.figure_specialists_active:
            return blk
        if (not is_figure) and blk.block_type in SKIP_RECOG_TYPES:
            return blk

        crop: Image.Image | None = None
        resized: Image.Image | None = None
        px_capped: Image.Image | None = None
        z_crop: Image.Image | None = None
        try:
            loop = asyncio.get_running_loop()
            crop = await loop.run_in_executor(
                self._cpu_pool,
                lambda: self._crop_block_for_stage2(
                    rgb,
                    blk,
                    padding=self.config.crop_padding,
                ),
            )
            if self.config.skip_blank_crops and _is_blank_crop(crop):
                self._inc_metric("skipped_blank_crops")
                return LayoutBlock(blk.block_type, blk.bbox_norm, blk.angle, "", blk.polygon_norm)

            if is_figure:
                return await self._recognize_figure_specialist_async(
                    http, sem, crop, blk, page_area=rgb.width * rgb.height
                )

            max_edge = self.config.stage2_table_max_edge if blk.block_type == "table" else self.config.stage2_max_edge
            resized = _resize_max_edge(crop, max_edge)
            work_img = resized
            if blk.block_type == "table" and self.config.stage2_table_max_pixels > 0:
                px_capped = _cap_max_pixels(work_img, self.config.stage2_table_max_pixels)
                work_img = px_capped

            channel_model: str | None = None
            channel_pool: str | None = None
            if blk.block_type == "table":
                prompt, max_tok, pp, fp, rp = (
                    NATIVE_PROMPTS["table"],
                    self.config.max_tokens_table,
                    1.0,
                    0.005,
                    1.0,
                )
                is_formula, is_table, is_text = False, True, False
                channel_pool = "table"
                if self.config.table_lora_model:
                    channel_model = self.config.table_lora_model
                    self._inc_metric("lora_table_routed")
            elif blk.block_type in FORMULA_BLOCK_TYPES:
                prompt, max_tok, pp, fp, rp = (
                    NATIVE_PROMPTS["formula"],
                    self.config.max_tokens_formula,
                    1.0,
                    0.05,
                    self.config.formula_repetition_penalty,
                )
                is_formula, is_table, is_text = True, False, False
                channel_pool = "formula"
                if self.config.formula_lora_model:
                    channel_model = self.config.formula_lora_model
                    self._inc_metric("lora_formula_routed")
            elif blk.block_type == "code":
                prompt, max_tok, pp, fp, rp = (
                    NATIVE_PROMPTS["code"],
                    self.config.max_tokens_code,
                    1.0,
                    0.05,
                    1.0,
                )
                is_formula, is_table, is_text = False, False, False
            else:
                prompt, max_tok, pp, fp, rp = (
                    NATIVE_PROMPTS["text"],
                    self.config.max_tokens_text,
                    1.0,
                    0.05,
                    1.0,
                )
                is_formula, is_table, is_text = False, False, True
                channel_pool = "text"
                if self.config.text_lora_model:
                    channel_model = self.config.text_lora_model
                    self._inc_metric("lora_text_routed")

            cw, ch = work_img.size
            is_narrow_strip = (not is_table) and min(cw, ch) <= 64 and (cw * ch) <= 80_000
            first_max_tok = min(max_tok, 512) if (is_text and is_narrow_strip) else max_tok

            want_lp = (
                self._call_vlm_override is None
                and self.config.enable_tts
                and self.config.tts_logprob_gated
                and (
                    (is_text and self.config.tts_text_enabled)
                    or (is_table and self.config.tts_table_enabled)
                    or (is_formula and self.config.tts_formula_enabled and self.config.tts_formula_cjk_zoom)
                )
            )
            raw, orig_lp, finish_reason = await self._call_vlm_detailed_async(
                http,
                sem,
                work_img,
                prompt,
                max_tokens=first_max_tok,
                model_override=channel_model,
                channel_pool=channel_pool,
                presence_penalty=pp,
                frequency_penalty=fp,
                repetition_penalty=rp,
                request_logprobs=want_lp,
            )
            if self.config.enable_loop_retry:
                raw, orig_lp = await self._recover_degenerate_block_async(
                    http,
                    sem,
                    work_img,
                    prompt,
                    blk.block_type,
                    raw,
                    orig_lp,
                    finish_reason,
                    max_tok=max_tok,
                    first_max_tok=first_max_tok,
                    pp=pp,
                    fp=fp,
                    want_lp=want_lp,
                    is_formula=is_formula,
                    is_table=is_table,
                    is_text=is_text,
                    is_narrow_strip=is_narrow_strip,
                    model_override=channel_model,
                    channel_pool=channel_pool,
                )

            # Non-Destructive Table Rescues (strictly guarded: never overwrite an already good closed table)
            orig_html_pre = ""
            orig_sig: dict[str, Any] | None = None
            good_closed_table = False
            if is_table:
                orig_html_pre = format_block_content("table", raw)
                orig_sig = compute_table_signature(orig_html_pre) if "<table" in orig_html_pre.lower() else None
                if eff_opts["enable_table_reread"] and self._call_vlm_override is None:
                    raw_low = (raw or "").lower()
                    html_low = (orig_html_pre or "").lower()
                    is_unclosed_table = ("<table" in raw_low and "</table>" not in raw_low) or (
                        finish_reason == "length" and ("<table" in html_low or "<fcel>" in raw_low)
                    )
                    rescue_max_tok = min(8192, max(max_tok * 2, 6144))
                    if is_unclosed_table and (rescue_max_tok > max_tok or finish_reason == "length"):
                        self._inc_metric("table_unclosed_8192_trig")
                        cand_u, cand_u_lp, cand_u_fr = await self._call_vlm_detailed_async(
                            http,
                            sem,
                            work_img,
                            prompt,
                            max_tokens=rescue_max_tok,
                            model_override=channel_model,
                            channel_pool=channel_pool,
                            temperature_override=0.0,
                            presence_penalty=0.0,
                            frequency_penalty=0.0,
                            repetition_penalty=1.0,
                            request_logprobs=True,
                        )
                        cand_u_html = format_block_content("table", cand_u)
                        cand_u_sig = compute_table_signature(cand_u_html) if "<table" in cand_u_html.lower() else None
                        cand_u_raw_low = (cand_u or "").lower()
                        cand_u_closed = ("<table" in cand_u_raw_low and "</table>" in cand_u_raw_low) or (
                            cand_u_fr != "length" and cand_u_sig is not None and bool(cand_u_sig["valid"])
                        )
                        orig_rows = int(orig_sig["nonempty_rows"]) if orig_sig is not None else 0
                        orig_nums = len(orig_sig["num_tokens"]) if orig_sig is not None else 0
                        if (
                            cand_u_closed
                            and cand_u_sig is not None
                            and cand_u_sig["valid"]
                            and int(cand_u_sig["nonempty_rows"]) >= orig_rows
                            and len(cand_u_sig["num_tokens"]) >= orig_nums
                        ):
                            self._inc_metric("table_unclosed_8192_rescued")
                            raw, orig_lp, finish_reason = cand_u, cand_u_lp, cand_u_fr
                            orig_html_pre, orig_sig = cand_u_html, cand_u_sig

                    good_closed_table = _is_good_closed_table(raw, orig_html_pre, orig_sig, orig_lp)
                    if not good_closed_table:
                        is_empty_or_broken = (
                            not (orig_html_pre or "").strip()
                            or "<table" not in (orig_html_pre or "").lower()
                            or orig_sig is None
                            or not orig_sig.get("valid")
                            or int(orig_sig.get("nonempty_rows", 0)) == 0
                        )
                        if is_empty_or_broken:
                            self._inc_metric("table_broken_pad24_clahe_trig")
                            rescue_crop: Image.Image | None = None
                            try:
                                rescue_crop = await loop.run_in_executor(
                                    self._cpu_pool,
                                    lambda: _prepare_table_pad24_clahe_crop(
                                        rgb,
                                        blk,
                                        max_edge=self.config.stage2_table_max_edge,
                                        max_pixels=self.config.stage2_table_max_pixels,
                                    ),
                                )
                                cand_b, cand_b_lp, cand_b_fr = await self._call_vlm_detailed_async(
                                    http,
                                    sem,
                                    rescue_crop,
                                    prompt,
                                    max_tokens=max_tok,
                                    model_override=channel_model,
                                    channel_pool=channel_pool,
                                    temperature_override=0.0,
                                    presence_penalty=0.0,
                                    frequency_penalty=0.0,
                                    repetition_penalty=1.0,
                                    request_logprobs=True,
                                )
                            finally:
                                if rescue_crop is not None and rescue_crop is not rgb:
                                    _safe_close_image(rescue_crop)
                            cand_b_html = format_block_content("table", cand_b)
                            cand_b_sig = (
                                compute_table_signature(cand_b_html) if "<table" in cand_b_html.lower() else None
                            )
                            min_req_rows = (
                                int(orig_sig["nonempty_rows"])
                                if (orig_sig is not None and orig_sig.get("valid"))
                                else 1
                            )
                            if (
                                cand_b_sig is not None
                                and cand_b_sig["valid"]
                                and int(cand_b_sig["nonempty_rows"]) >= max(1, min_req_rows)
                            ):
                                self._inc_metric("table_broken_pad24_clahe_rescued")
                                raw, orig_lp, finish_reason = cand_b, cand_b_lp, cand_b_fr
                                orig_html_pre, orig_sig = cand_b_html, cand_b_sig
                                good_closed_table = _is_good_closed_table(raw, orig_html_pre, orig_sig, orig_lp)

            # Single-Model Test-Time Scaling (Formula MBR + CJK 1.5x zoom, Surgical Greedy Table Verifier, Tightened Text TTS)
            if self.config.enable_tts and self._call_vlm_override is None:
                loop = asyncio.get_running_loop()
                if is_formula and self.config.tts_formula_enabled:
                    trig, f_reason = should_trigger_formula_tts(
                        raw,
                        work_img.size,
                        enable_cjk_zoom=self.config.tts_formula_cjk_zoom,
                    )
                    if trig:
                        self._inc_metric("tts_formula_triggered")
                        if f_reason == "formula_cjk_clean_zoom":
                            z_crop = await loop.run_in_executor(
                                self._cpu_pool,
                                lambda: upscale_crop_for_tts(work_img, scale=1.5, max_edge=2048, sharpness=1.05),
                            )
                            cand_f, cand_lp = await self._call_vlm_with_lp_async(
                                http,
                                sem,
                                z_crop,
                                prompt,
                                max_tokens=max_tok,
                                model_override=channel_model,
                                channel_pool=channel_pool,
                                temperature_override=0.0,
                                presence_penalty=pp,
                                frequency_penalty=fp,
                                repetition_penalty=rp,
                                request_logprobs=True,
                            )
                            if accept_cjk_formula_candidate(raw, orig_lp, cand_f, cand_lp):
                                self._inc_metric("tts_formula_changed")
                                raw = cand_f
                        else:
                            z_crop = await loop.run_in_executor(self._cpu_pool, lambda: formula_tts_zoom_crop(work_img))
                            sched = [(z_crop, 0.0), (z_crop, 0.18), (z_crop, 0.30)][: max(1, self.config.tts_formula_n - 1)]
                            extra = await asyncio.gather(
                                *(
                                    self._call_vlm_async(
                                        http,
                                        sem,
                                        c_img,
                                        prompt,
                                        max_tokens=max_tok,
                                        model_override=channel_model,
                                        channel_pool=channel_pool,
                                        temperature_override=t_val,
                                        presence_penalty=pp,
                                        frequency_penalty=fp,
                                        repetition_penalty=rp,
                                    )
                                    for c_img, t_val in sched
                                )
                            )
                            chosen = select_mbr_candidate([raw, *extra], blk.block_type)
                            if chosen != raw:
                                self._inc_metric("tts_formula_changed")
                            raw = chosen
                elif is_text and self.config.tts_text_enabled:
                    trig, _ = should_trigger_logprob_text_tts(
                        raw,
                        work_img.size,
                        orig_lp,
                        mean_thresh=self.config.tts_text_logprob_thresh,
                        lowconf_thresh=self.config.tts_text_lowconf_ratio,
                        tightened_v32b=self.config.tts_text_v32b,
                    )
                    if trig:
                        self._inc_metric("tts_text_triggered")
                        z_crop = await loop.run_in_executor(
                            self._cpu_pool,
                            lambda: upscale_crop_for_tts(work_img, scale=1.75, max_edge=2048, sharpness=1.10),
                        )
                        cand_tx, cand_lp = await self._call_vlm_with_lp_async(
                            http,
                            sem,
                            z_crop,
                            prompt,
                            max_tokens=max_tok,
                            model_override=channel_model,
                            channel_pool=channel_pool,
                            temperature_override=0.0,
                            presence_penalty=pp,
                            frequency_penalty=fp,
                            request_logprobs=True,
                        )
                        if accept_logprob_text_candidate(
                            raw,
                            orig_lp,
                            cand_tx,
                            cand_lp,
                            tightened_v32b=self.config.tts_text_v32b,
                        ):
                            self._inc_metric("tts_text_changed")
                            raw = cand_tx
                            orig_lp = cand_lp
                elif is_table and self.config.tts_table_enabled:
                    trig, t_reason = should_trigger_surgical_table_tts(
                        raw,
                        crop.size,
                        orig_lp,
                        mean_thresh=self.config.tts_table_logprob_thresh,
                        mega_edge=self.config.tts_table_mega_edge,
                        mega_lp_thresh=self.config.tts_table_mega_lp_thresh,
                    )
                    if trig:
                        self._inc_metric("tts_table_triggered")
                        self._inc_metric(f"tts_table:{t_reason}")
                        target_edge = max(1600, int(self.config.tts_table_max_edge))
                        pass1_cap = (
                            self.config.stage2_table_max_edge
                            if self.config.stage2_table_max_edge > 0
                            else self.config.stage2_max_edge
                        )
                        longest = max(crop.size)
                        if longest >= target_edge:
                            def _fit_lanczos() -> Image.Image:
                                c_rgb = crop.convert("RGB")
                                c_w, c_h = c_rgb.size
                                sc = target_edge / float(max(1, max(c_w, c_h)))
                                return c_rgb.resize(
                                    (max(28, int(round(c_w * sc))), max(28, int(round(c_h * sc)))),
                                    Image.Resampling.LANCZOS,
                                )

                            z_crop = await loop.run_in_executor(self._cpu_pool, _fit_lanczos)
                            pass2_img = z_crop
                        elif pass1_cap < target_edge and longest > pass1_cap:
                            pass2_img = crop
                        else:
                            z_crop = await loop.run_in_executor(
                                self._cpu_pool,
                                lambda: upscale_crop_for_tts(crop, scale=1.35, max_edge=target_edge, sharpness=1.08),
                            )
                            pass2_img = z_crop
                        cand_tb, cand_lp = await self._call_vlm_with_lp_async(
                            http,
                            sem,
                            pass2_img,
                            prompt,
                            max_tokens=max_tok,
                            model_override=channel_model,
                            channel_pool=channel_pool,
                            temperature_override=0.0,
                            presence_penalty=pp,
                            frequency_penalty=fp,
                            request_logprobs=True,
                        )
                        if accept_surgical_table_candidate(raw, orig_lp, cand_tb, cand_lp):
                            self._inc_metric("tts_table_changed")
                            self._inc_metric(f"tts_table_changed:{t_reason}")
                            raw = cand_tb

            out_blk = LayoutBlock(
                block_type=blk.block_type,
                bbox_norm=blk.bbox_norm,
                angle=blk.angle,
                content=format_block_content(blk.block_type, raw),
                polygon_norm=blk.polygon_norm,
                logprob_stats=orig_lp if (orig_lp is not None and orig_lp.valid) else None,
            )
            if is_table and blk.angle == 0 and "<table" in (out_blk.content or "").lower():
                dem_metrics: Counter[str] = Counter()
                c_for_dem = crop
                out_blk = await loop.run_in_executor(
                    self._cpu_pool,
                    lambda: demote_unruled_single_col_prose_table(c_for_dem, out_blk, metrics=dem_metrics),
                )
                for mk, mv in dem_metrics.items():
                    self._inc_metric(mk, mv)
            return out_blk
        finally:
            _safe_close_image(z_crop)
            if px_capped is not None and px_capped is not resized and px_capped is not crop:
                _safe_close_image(px_capped)
            if resized is not None and resized is not crop:
                _safe_close_image(resized)
            _safe_close_image(crop)

    async def parse_page_async(
        self,
        image: Image.Image,
        *,
        http: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        allow_upscale: bool = True,
        options: dict[str, Any] | None = None,
        page_meta: dict[str, Any] | None = None,
    ) -> tuple[tuple[int, int], list[LayoutBlock]]:
        """Parse a single PIL page image asynchronously via the unified two-stage pipeline."""
        del page_meta
        eff = self._resolve_options(options)
        orig_w, orig_h = image.size
        rgb, owned_rgb = _to_rgb_white_bg(image)
        work_img = rgb
        upscaled = False
        layout_img: Image.Image | None = None
        fb_img: Image.Image | None = None
        try:
            loop = asyncio.get_running_loop()
            if allow_upscale and self.config.min_image_long_edge > 0:
                work_img, upscaled = _upscale_low_res_image(
                    rgb,
                    target_long_edge=self.config.min_image_long_edge,
                    max_scale=self.config.min_image_max_scale,
                    min_short_edge=self.config.min_image_short_edge,
                )
                if upscaled:
                    self._inc_metric("low_res_upscaled_pages")

            layout_img = work_img.resize(self.config.layout_size, Image.Resampling.BICUBIC)
            layout_model = self.config.layout_lora_model or None
            if layout_model:
                self._inc_metric("lora_layout_routed")
            raw_layout, _, s1_fr = await self._call_vlm_detailed_async(
                http,
                sem,
                layout_img,
                NATIVE_PROMPTS["layout"],
                max_tokens=self.config.max_tokens_stage1,
                model_override=layout_model,
                channel_pool="layout",
            )
            if s1_fr == "length":
                self._inc_metric("stage1_length_hit")
            blocks = parse_layout_output(raw_layout)
            # Guard against Stage-1 malformed `<box:` or repetition loops before falling back
            if (not blocks or s1_fr == "length") and (
                "<box:" in raw_layout or has_degenerate_loop(raw_layout, "text")
            ):
                self._inc_metric("stage1_loop_retry")
                retry_layout, _, _ = await self._call_vlm_detailed_async(
                    http,
                    sem,
                    layout_img,
                    NATIVE_PROMPTS["layout"],
                    max_tokens=self.config.max_tokens_stage1,
                    model_override=layout_model,
                    channel_pool="layout",
                    temperature_override=0.0,
                    frequency_penalty=0.15,
                    repetition_penalty=1.12,
                )
                retry_blocks = parse_layout_output(retry_layout)
                if retry_blocks and (not blocks or len(retry_blocks) >= len(blocks)):
                    blocks = retry_blocks
                    self._inc_metric("stage1_loop_retry_recovered")
            _safe_close_image(layout_img)
            layout_img = None

            has_content = any(
                (b.block_type not in DISCARD_TYPES and b.block_type not in SKIP_RECOG_TYPES and b.block_type != "seal")
                or (b.block_type in FIGURE_BLOCK_TYPES and self.config.figure_specialists_active)
                for b in blocks
            )
            if not blocks or not has_content:
                fb_img = _resize_max_edge(work_img, self.config.stage2_max_edge)
                raw_txt, fb_lp, fb_fr = await self._call_vlm_detailed_async(
                    http,
                    sem,
                    fb_img,
                    NATIVE_PROMPTS["text"],
                    max_tokens=self.config.max_tokens_text,
                    presence_penalty=1.0,
                    frequency_penalty=0.05,
                )
                if self.config.enable_loop_retry and (
                    "<box:" in raw_txt
                    or fb_fr == "length"
                    or has_degenerate_loop(raw_txt, "text")
                ):
                    raw_txt, fb_lp = await self._recover_degenerate_block_async(
                        http,
                        sem,
                        fb_img,
                        NATIVE_PROMPTS["text"],
                        "text",
                        raw_txt,
                        fb_lp,
                        fb_fr,
                        max_tok=self.config.max_tokens_text,
                        first_max_tok=self.config.max_tokens_text,
                        pp=1.0,
                        fp=0.05,
                        want_lp=False,
                        is_formula=False,
                        is_table=False,
                        is_text=True,
                        is_narrow_strip=False,
                    )
                fb_blocks = parse_layout_output(raw_txt)
                if fb_blocks:
                    blocks = fb_blocks
                else:
                    fb_list = [
                        LayoutBlock("text", (0.0, 0.0, 1.0, 1.0), 0, format_block_content("text", raw_txt))
                    ]
                    if self.config.enable_script_consistency_guard:
                        fb_list = await self._apply_script_consistency_guard_async(http, sem, work_img, fb_list)
                    return (orig_w, orig_h), fb_list

            raw_recognized = list(
                await asyncio.gather(
                    *(self._recognize_block_async(http, sem, work_img, blk, eff=eff) for blk in blocks)
                )
            )
            recognized: list[LayoutBlock] = []
            for rb in raw_recognized:
                if rb.block_type in FORMULA_BLOCK_TYPES and rb.angle == 0 and (rb.content or "").strip():
                    split_metrics: Counter[str] = Counter()
                    sp_blks = await loop.run_in_executor(
                        self._cpu_pool,
                        lambda b=rb, m=split_metrics: split_stacked_display_equations(work_img, b, metrics=m),
                    )
                    for mk, mv in split_metrics.items():
                        self._inc_metric(mk, mv)
                    recognized.extend(sp_blks)
                else:
                    recognized.append(rb)
            # Opt-in missed borderless-table Stage-1 rescue (runs ONLY on pages with 0 detected tables)
            if (
                eff["enable_table_reread"]
                and eff["enable_borderless_table_rescue"]
                and self._call_vlm_override is None
                and recognized
                and not any(b.block_type == "table" for b in recognized)
            ):
                bl_regions = await loop.run_in_executor(
                    self._cpu_pool,
                    lambda: detect_missed_borderless_table_regions(work_img, recognized, max_regions=2),
                )
                if bl_regions:
                    bl_replace: dict[int, LayoutBlock] = {}
                    bl_remove: set[int] = set()
                    for reg in bl_regions:
                        self._inc_metric("borderless_table_rescue_trig")
                        ubox = reg["union_bbox"]
                        u_blk = LayoutBlock("table", ubox, 0, "")
                        cand_blk = await self._recognize_block_async(http, sem, work_img, u_blk, eff=eff)
                        cand_html = (cand_blk.content or "").strip()
                        cand_sig = compute_table_signature(cand_html) if "<table" in cand_html.lower() else None
                        orig_texts = [recognized[i].content for i in reg["indices"]]
                        if accept_missed_borderless_table_rescue(orig_texts, cand_html, cand_sig):
                            self._inc_metric("borderless_table_rescue_changed")
                            anchor = reg["indices"][0]
                            bl_replace[anchor] = LayoutBlock(
                                "table",
                                ubox,
                                0,
                                cand_html,
                                logprob_stats=cand_blk.logprob_stats,
                            )
                            bl_remove.update(reg["indices"])
                    if bl_replace:
                        recognized = [
                            bl_replace[i] if i in bl_replace else b
                            for i, b in enumerate(recognized)
                            if i not in bl_remove or i in bl_replace
                        ]
            if self.config.enable_script_consistency_guard and recognized:
                recognized = await self._apply_script_consistency_guard_async(http, sem, work_img, recognized)
            return (orig_w, orig_h), recognized
        finally:
            _safe_close_image(layout_img)
            if fb_img is not None and fb_img is not work_img:
                _safe_close_image(fb_img)
            if upscaled and work_img is not rgb:
                _safe_close_image(work_img)
            if owned_rgb:
                _safe_close_image(rgb)

    async def _apply_script_consistency_guard_async(
        self,
        http: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        page_image: Image.Image,
        blocks: list[LayoutBlock],
    ) -> list[LayoutBlock]:
        """Closed-loop two-pass script consistency, loop, and residual markup verification."""
        if not blocks:
            return blocks

        active_texts = [
            (b.content or "") if b.block_type not in DISCARD_TYPES else ""
            for b in blocks
        ]
        active_types = [b.block_type for b in blocks]
        suspect_reasons, page_non_cjk_map = evaluate_page_script_guard(
            active_texts,
            active_types,
            logprob_stats=[b.logprob_stats for b in blocks],
        )
        if not suspect_reasons:
            return blocks

        out: list[LayoutBlock] = []
        for idx, blk in enumerate(blocks):
            reason = suspect_reasons.get(idx)
            if reason is None:
                out.append(blk)
                continue

            content = blk.content or ""
            page_is_non_cjk = bool(page_non_cjk_map.get(idx, False))
            self._inc_metric("script_guard_triggered")
            updated_content = content
            crop: Image.Image | None = None
            resized: Image.Image | None = None
            try:
                if blk.block_type not in SKIP_RECOG_TYPES and blk.block_type != "table":
                    crop = crop_block_image(page_image, blk, padding=self.config.crop_padding)
                    if crop.width >= 8 and crop.height >= 8:
                        resized = _resize_max_edge(crop, self.config.stage2_max_edge)
                        retry_prompt = build_script_faithful_retry_prompt(blk.block_type)
                        retry_max_tok = (
                            self.config.max_tokens_formula
                            if blk.block_type in FORMULA_BLOCK_TYPES
                            else self.config.max_tokens_text
                        )
                        retry_raw = await self._call_vlm_async(
                            http,
                            sem,
                            resized,
                            retry_prompt,
                            max_tokens=retry_max_tok,
                            temperature_override=0.0,
                            repetition_penalty=1.05,
                            frequency_penalty=0.05,
                        )
                        self._inc_metric("script_guard_retries")
                        if is_unreadable_sentinel(retry_raw):
                            updated_content = ""
                        else:
                            cand = format_block_content(blk.block_type, strip_residual_markup(retry_raw, blk.block_type))
                            if (
                                not is_unreadable_sentinel(cand)
                                and needs_script_consistency_retry(
                                    cand, blk.block_type, page_is_non_cjk=page_is_non_cjk
                                )
                                is None
                                and (
                                    reason != "spurious_hangul_leakage"
                                    or detect_spurious_hangul_leakage(cand, page_is_non_hangul=True) is None
                                )
                            ):
                                updated_content = cand
                            elif reason == "residual_markup":
                                updated_content = strip_residual_markup(content, blk.block_type)
                            elif reason == "degenerate_loop":
                                is_tbl = blk.block_type == "table" or "<table" in content.lower()
                                updated_content = ""
                                for c_src in (cand, content):
                                    if not c_src or (is_tbl and "<table" not in c_src.lower()):
                                        continue
                                    trunc = truncate_degenerate_loop(c_src, "table" if is_tbl else blk.block_type)
                                    low_t = trunc.lower()
                                    vis = re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", trunc) if is_tbl else trunc)
                                    struct_ok = (not is_tbl) or (
                                        "<table" in low_t and "<tr" in low_t and ("<td" in low_t or "<th" in low_t)
                                    )
                                    if (
                                        struct_ok
                                        and len(vis) >= 20
                                        and needs_script_consistency_retry(
                                            trunc, "table" if is_tbl else blk.block_type, page_is_non_cjk=page_is_non_cjk
                                        )
                                        is None
                                    ):
                                        updated_content = trunc
                                        break
                            else:
                                updated_content = ""
                else:
                    if reason == "residual_markup":
                        updated_content = strip_residual_markup(content, blk.block_type)
                    elif reason == "degenerate_loop":
                        is_tbl = blk.block_type == "table" or "<table" in content.lower()
                        trunc = truncate_degenerate_loop(content, "table" if is_tbl else blk.block_type)
                        low_t = trunc.lower()
                        vis = re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", trunc) if is_tbl else trunc)
                        struct_ok = (not is_tbl) or (
                            "<table" in low_t and "<tr" in low_t and ("<td" in low_t or "<th" in low_t)
                        )
                        if (
                            struct_ok
                            and len(vis) >= 20
                            and needs_script_consistency_retry(
                                trunc, "table" if is_tbl else blk.block_type, page_is_non_cjk=page_is_non_cjk
                            )
                            is None
                        ):
                            updated_content = trunc
                        else:
                            updated_content = ""
                    else:
                        updated_content = ""
            except Exception:
                updated_content = strip_residual_markup(content, blk.block_type) if reason == "residual_markup" else ""
            finally:
                if resized is not None and resized is not crop:
                    _safe_close_image(resized)
                _safe_close_image(crop)

            if updated_content != content:
                self._inc_metric("script_guard_cleaned")
            out.append(
                LayoutBlock(
                    blk.block_type,
                    blk.bbox_norm,
                    blk.angle,
                    updated_content,
                    polygon_norm=blk.polygon_norm,
                    figure_understanding=blk.figure_understanding,
                    logprob_stats=blk.logprob_stats,
                )
            )

        # Zero-cost final deterministic sweep ensuring zero residual suspect blocks survive post-retry
        post_texts = [(b.content or "") if b.block_type not in DISCARD_TYPES else "" for b in out]
        post_types = [b.block_type for b in out]
        residual_suspects, _ = evaluate_page_script_guard(
            post_texts,
            post_types,
            logprob_stats=[b.logprob_stats for b in out],
        )
        if residual_suspects:
            nonempty_post = sum(1 for b in out if b.block_type not in DISCARD_TYPES and (b.content or "").strip())
            for idx, r in residual_suspects.items():
                blk = out[idx]
                if not blk.content:
                    continue
                if r == "residual_markup":
                    cleaned = strip_residual_markup(blk.content, blk.block_type)
                elif r == "degenerate_loop":
                    bx0, by0, bx1, by1 = blk.bbox_norm
                    blk_area = max(0.0, float(bx1) - float(bx0)) * max(0.0, float(by1) - float(by0))
                    is_tbl = blk.block_type == "table" or "<table" in blk.content.lower()
                    if is_tbl or blk_area >= 0.40 or nonempty_post <= 1:
                        trunc = truncate_degenerate_loop(blk.content, "table" if is_tbl else blk.block_type)
                        vis = re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", trunc) if is_tbl else trunc)
                        low_t = trunc.lower()
                        s_ok = (not is_tbl) or ("<table" in low_t and "<tr" in low_t and ("<td" in low_t or "<th" in low_t))
                        cleaned = (
                            trunc
                            if (
                                s_ok
                                and len(vis) >= 20
                                and needs_script_consistency_retry(
                                    trunc,
                                    "table" if is_tbl else blk.block_type,
                                    page_is_non_cjk=bool(page_non_cjk_map.get(idx, False)),
                                )
                                is None
                            )
                            else ""
                        )
                    else:
                        cleaned = ""
                else:
                    cleaned = ""
                if cleaned != blk.content:
                    self._inc_metric("script_guard_cleaned")
                out[idx] = LayoutBlock(
                    blk.block_type,
                    blk.bbox_norm,
                    blk.angle,
                    cleaned,
                    polygon_norm=blk.polygon_norm,
                    figure_understanding=blk.figure_understanding,
                    logprob_stats=blk.logprob_stats,
                )
        return out

    async def _parse_page_with_isolation_async(
        self,
        page_idx: int,
        image: Image.Image | None,
        *,
        http: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        options: dict[str, Any] | None = None,
    ) -> tuple[tuple[int, int], list[LayoutBlock], dict[str, Any]]:
        t0 = time.monotonic()
        self._inc_metric("pages_total")
        if not self.config.enable_page_fault_isolation:
            assert image is not None
            size, blocks = await self.parse_page_async(image, http=http, sem=sem, options=options)
            pm: dict[str, Any] = {
                "page_idx": page_idx,
                "status": "ok",
                "width": int(size[0]),
                "height": int(size[1]),
                "blocks_total": len(blocks),
                "retried": False,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }
            return size, blocks, pm

        w, h = 0, 0
        try:
            if image is None:
                raise ValueError("Empty/None page image")
            w, h = image.size
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid image dimensions: {w}x{h}")
            size, blocks = await self.parse_page_async(image, http=http, sem=sem, options=options)
            pm = {
                "page_idx": page_idx,
                "status": "ok",
                "width": int(size[0]),
                "height": int(size[1]),
                "blocks_total": len(blocks),
                "retried": False,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }
            return size, blocks, pm
        except Exception as exc1:
            self._inc_metric("page_retries_total")
            retry_img: Image.Image | None = None
            try:
                if image is None:
                    raise exc1
                loop = asyncio.get_running_loop()
                retry_img = await loop.run_in_executor(
                    self._cpu_pool,
                    lambda: _downscale_for_retry(image, max_side=self.config.page_retry_max_edge),
                )
                r_size, blocks = await self.parse_page_async(
                    retry_img, http=http, sem=sem, allow_upscale=False, options=options
                )
                self._inc_metric("page_retry_succeeded")
                eff_w, eff_h = (w or r_size[0], h or r_size[1])
                pm_retry: dict[str, Any] = {
                    "page_idx": page_idx,
                    "status": "ok",
                    "width": int(eff_w),
                    "height": int(eff_h),
                    "blocks_total": len(blocks),
                    "retried": True,
                    "retry_reason": f"{type(exc1).__name__}: {str(exc1)[:200]}",
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                }
                return (eff_w, eff_h), blocks, pm_retry
            except Exception as exc2:
                self._inc_metric("page_errors_total")
                return _make_page_error_result(
                    page_idx, w, h, exc2, elapsed_ms=(time.monotonic() - t0) * 1000.0, retried=True
                )
            finally:
                _safe_close_image(retry_img)

    async def parse_images_async(
        self,
        images: list[Image.Image],
        *,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Parse a list of page images concurrently with bounded in-flight window and fault isolation."""
        eff = self._resolve_options(options)
        total = len(images)
        if total == 0:
            return blocks_to_artifacts(
                [], include_table_semantics=self.config.enable_table_semantics, page_metrics=[]
            )

        http, sem = self._get_async_resources()
        inflight_limit = max(1, min(self.config.effective_max_inflight_pages, total))
        worker_count = max(1, min(self.config.page_workers, inflight_limit, total))
        inflight_sem = asyncio.Semaphore(inflight_limit)
        next_idx = 0
        results: list[tuple[tuple[int, int], list[LayoutBlock], dict[str, Any]] | None] = [None] * total

        async def _worker() -> None:
            nonlocal next_idx
            while True:
                if next_idx >= total:
                    return
                p_idx = next_idx
                next_idx += 1
                async with inflight_sem:
                    results[p_idx] = await self._parse_page_with_isolation_async(
                        p_idx, images[p_idx], http=http, sem=sem, options=options
                    )

        await asyncio.gather(*(_worker() for _ in range(worker_count)))
        pages_blocks = [(r[0], r[1]) for r in results if r is not None]
        page_metrics = [r[2] for r in results if r is not None]
        artifacts = blocks_to_artifacts(
            pages_blocks,
            include_table_semantics=self.config.enable_table_semantics,
            page_metrics=page_metrics,
        )
        if self.config.enable_table_semantics and artifacts.get("tables_structured"):
            self._inc_metric("structured_tables_extracted", len(artifacts["tables_structured"]))
        return self._attach_doc_artifacts(artifacts, pages_blocks, eff)

    async def parse_bytes_async(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        dpi: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Parse PDF or image bytes asynchronously using bounded-memory streaming PDF rasterization."""
        eff = self._resolve_options(options)
        use_dpi = dpi if (dpi is not None and dpi > 0) else self.config.default_dpi
        loop = asyncio.get_running_loop()

        if not _is_pdf_payload(filename, raw_bytes):
            max_pixels = max(250_000_000, max(1024, int(self.config.max_render_edge)) ** 2 * 4)

            def _decode_img() -> Image.Image:
                try:
                    with Image.open(io.BytesIO(raw_bytes)) as opened:
                        w, h = opened.size
                        if w <= 0 or h <= 0:
                            raise ValueError(f"Invalid image dimensions: {w}x{h}")
                        if w * h > max_pixels:
                            raise ValueError(
                                f"Image dimensions {w}x{h} ({w * h} pixels) exceed safety cap ({max_pixels} pixels)"
                            )
                        rgb, owned = _to_rgb_white_bg(opened)
                        return rgb if owned else rgb.copy()
                except OSError as exc:
                    raise ValueError(f"Corrupt or truncated image: {exc}") from exc

            img = await loop.run_in_executor(self._cpu_pool, _decode_img)
            try:
                return await self.parse_images_async([img], options=options)
            finally:
                _safe_close_image(img)

        import pypdfium2 as pdfium

        def _open_pdf_and_count() -> tuple[Any, int]:
            with _PDFIUM_LOCK:
                d = pdfium.PdfDocument(raw_bytes)
                try:
                    return d, len(d)
                except Exception:
                    d.close()
                    raise

        doc, page_count = await loop.run_in_executor(self._cpu_pool, _open_pdf_and_count)
        try:
            if page_count > self.config.max_pages_per_request:
                raise ValueError(
                    f"PDF page count {page_count} exceeds max_pages={self.config.max_pages_per_request}"
                )
            if page_count == 0:
                return blocks_to_artifacts(
                    [], include_table_semantics=self.config.enable_table_semantics, page_metrics=[]
                )

            http, sem = self._get_async_resources()
            zoom = use_dpi / 72.0
            max_render_edge = max(0, int(self.config.max_render_edge))
            inflight_limit = max(1, min(self.config.effective_max_inflight_pages, page_count))
            worker_count = max(1, min(self.config.page_workers, inflight_limit, page_count))
            inflight_sem = asyncio.Semaphore(inflight_limit)
            next_idx = 0
            results: list[tuple[tuple[int, int], list[LayoutBlock], dict[str, Any]] | None] = [None] * page_count

            def _render_one_page(p_idx: int, cap_edge: int) -> Image.Image:
                with _PDFIUM_LOCK:
                    return _render_pdfium_page_unlocked(
                        doc,
                        p_idx,
                        zoom=zoom,
                        max_render_edge=cap_edge,
                    )

            async def _worker() -> None:
                nonlocal next_idx
                while True:
                    if next_idx >= page_count:
                        return
                    p_idx = next_idx
                    next_idx += 1
                    async with inflight_sem:
                        t_page = time.monotonic()
                        img: Image.Image | None = None
                        try:
                            try:
                                img = await loop.run_in_executor(
                                    self._cpu_pool, _render_one_page, p_idx, max_render_edge
                                )
                            except Exception:
                                if not self.config.enable_page_fault_isolation:
                                    raise
                                self._inc_metric("page_retries_total")
                                retry_cap = min(max(256, self.config.page_retry_max_edge), 1280)
                                try:
                                    img = await loop.run_in_executor(
                                        self._cpu_pool, _render_one_page, p_idx, retry_cap
                                    )
                                except Exception as exc_render2:
                                    self._inc_metric("page_errors_total")
                                    results[p_idx] = _make_page_error_result(
                                        p_idx, 0, 0, exc_render2,
                                        elapsed_ms=(time.monotonic() - t_page) * 1000.0,
                                        retried=True,
                                    )
                                    continue

                            results[p_idx] = await self._parse_page_with_isolation_async(
                                p_idx, img, http=http, sem=sem, options=options
                            )
                        finally:
                            _safe_close_image(img)
                            img = None

            await asyncio.gather(*(_worker() for _ in range(worker_count)))
            pages_blocks = [(r[0], r[1]) for r in results if r is not None]
            page_metrics = [r[2] for r in results if r is not None]
            artifacts = blocks_to_artifacts(
                pages_blocks,
                include_table_semantics=self.config.enable_table_semantics,
                page_metrics=page_metrics,
            )
            if self.config.enable_table_semantics and artifacts.get("tables_structured"):
                self._inc_metric("structured_tables_extracted", len(artifacts["tables_structured"]))
            return self._attach_doc_artifacts(artifacts, pages_blocks, eff)
        finally:
            def _close_pdf() -> None:
                with _PDFIUM_LOCK:
                    doc.close()

            await loop.run_in_executor(self._cpu_pool, _close_pdf)

    async def parse_figure_async(
        self,
        image: Image.Image,
        *,
        mode: str = "auto",
    ) -> dict[str, Any]:
        """Directly run the configured ``chart`` or ``diagram`` Multi-LoRA specialist on a standalone figure image."""
        http, sem = self._get_async_resources()
        resized = _resize_max_edge(image.convert("RGB"), self.config.stage2_figure_max_edge)
        try:
            chosen_mode = (mode or "auto").strip().lower()
            if chosen_mode == "diagram":
                mdl = self.config.diagram_lora_model or self.config.model_name
                raw = await self._call_vlm_async(
                    http, sem, resized, NATIVE_PROMPTS["diagram"],
                    max_tokens=self.config.max_tokens_figure,
                    model_override=mdl,
                    repetition_penalty=1.15,
                )
                md, meta = parse_figure_specialist_output(raw, specialist="diagram")
                return {"md_content": md, "figure_understanding": meta, "raw_output": raw}

            mdl = self.config.chart_lora_model or self.config.model_name
            raw = await self._call_vlm_async(
                http, sem, resized, NATIVE_PROMPTS["chart"],
                max_tokens=self.config.max_tokens_figure,
                model_override=mdl,
                repetition_penalty=1.05,
            )
            md, meta = parse_figure_specialist_output(raw, specialist="chart")
            if (
                chosen_mode == "auto"
                and self.config.diagram_lora_model
                and meta
                and meta.get("chart_type") == "diagram"
                and not meta.get("mermaid")
            ):
                raw_d = await self._call_vlm_async(
                    http, sem, resized, NATIVE_PROMPTS["diagram"],
                    max_tokens=self.config.max_tokens_figure,
                    model_override=self.config.diagram_lora_model,
                    repetition_penalty=1.15,
                )
                md_d, meta_d = parse_figure_specialist_output(raw_d, specialist="diagram")
                if md_d:
                    return {"md_content": md_d, "figure_understanding": meta_d, "raw_output": raw_d}
            return {"md_content": md, "figure_understanding": meta, "raw_output": raw}
        finally:
            _safe_close_image(resized)

    def parse_file(
        self,
        path: str | Path,
        *,
        dpi: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Synchronously parse a local PDF or image file."""
        p = Path(path)
        raw = p.read_bytes()

        async def _run() -> dict[str, Any]:
            try:
                return await self.parse_bytes_async(p.name, raw, dpi=dpi, options=options)
            finally:
                await self._aclose_current_loop_client()

        return asyncio.run(_run())
