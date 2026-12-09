"""Environment-driven configuration for Uzhi-OCR Client & Serving API.

All configuration environment variables use the canonical ``UZHI_OCR_*`` prefix.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

ENV_PREFIX = "UZHI_OCR_"
DEFAULT_MODEL_NAME = "uzhi-ocr-prism-3.2"
DEFAULT_VLLM_PORT = 8095
DEFAULT_SERVE_PORT = 18090
DEFAULT_VLLM_URL = f"http://127.0.0.1:{DEFAULT_VLLM_PORT}/v1"


def env_get(suffix: str) -> str | None:
    """Read an environment variable using the canonical ``UZHI_OCR_*`` prefix."""
    return os.getenv(f"{ENV_PREFIX}{suffix}")


def env_str(suffix: str, default: str, *, strip: bool = False, lower: bool = False) -> str:
    raw = env_get(suffix)
    val = default if raw is None else raw
    if strip:
        val = val.strip()
    if lower:
        val = val.lower()
    return val


def env_bool(suffix: str, default: bool) -> bool:
    raw = env_get(suffix)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_int(suffix: str, default: int, *, min_val: int | None = None, max_val: int | None = None) -> int:
    raw = env_get(suffix)
    val = default if (raw is None or not raw.strip()) else int(raw.strip())
    if min_val is not None:
        val = max(min_val, val)
    if max_val is not None:
        val = min(max_val, val)
    return val


def env_float(suffix: str, default: float) -> float:
    raw = env_get(suffix)
    return default if (raw is None or not raw.strip()) else float(raw.strip())


@dataclass
class UzhiOCRConfig:
    """Runtime configuration for Uzhi-OCR unified two-stage vLLM inference and HTTP serving."""

    vllm_url: str = field(default_factory=lambda: env_str("VLLM_URL", DEFAULT_VLLM_URL))
    specialist_vllm_url: str = field(default_factory=lambda: env_str("SPECIALIST_VLLM_URL", "", strip=True))
    model_name: str = field(default_factory=lambda: env_str("MODEL_NAME", DEFAULT_MODEL_NAME, strip=True))
    api_key: str = field(default_factory=lambda: env_str("API_KEY", "EMPTY"))

    # Optional per-channel Multi-LoRA adapters served on the same vLLM engine (blank = pure base model)
    formula_lora_model: str = field(default_factory=lambda: env_str("FORMULA_LORA_MODEL", "", strip=True))
    table_lora_model: str = field(default_factory=lambda: env_str("TABLE_LORA_MODEL", "", strip=True))
    text_lora_model: str = field(default_factory=lambda: env_str("TEXT_LORA_MODEL", "", strip=True))
    layout_lora_model: str = field(default_factory=lambda: env_str("LAYOUT_LORA_MODEL", "", strip=True))
    formula_vllm_url: str = field(default_factory=lambda: env_str("FORMULA_VLLM_URL", "", strip=True))
    table_vllm_url: str = field(default_factory=lambda: env_str("TABLE_VLLM_URL", "", strip=True))
    text_vllm_url: str = field(default_factory=lambda: env_str("TEXT_VLLM_URL", "", strip=True))
    layout_vllm_url: str = field(default_factory=lambda: env_str("LAYOUT_VLLM_URL", "", strip=True))

    # Optional Multi-LoRA figure specialists (chart / diagram)
    enable_figure_specialists: bool | None = field(
        default_factory=lambda: None
        if not (env_get("ENABLE_FIGURE_SPECIALISTS") or "").strip()
        else env_bool("ENABLE_FIGURE_SPECIALISTS", False)
    )
    chart_lora_model: str = field(default_factory=lambda: env_str("CHART_LORA_MODEL", "", strip=True))
    diagram_lora_model: str = field(default_factory=lambda: env_str("DIAGRAM_LORA_MODEL", "", strip=True))
    chart_tts_mode: str = field(default_factory=lambda: env_str("CHART_TTS_MODE", "clean_heal", strip=True, lower=True))
    figure_min_edge: int = field(default_factory=lambda: env_int("FIGURE_MIN_EDGE", 80))
    figure_min_area_ratio: float = field(default_factory=lambda: env_float("FIGURE_MIN_AREA_RATIO", 0.008))
    stage2_figure_max_edge: int = field(default_factory=lambda: env_int("STAGE2_FIGURE_MAX_EDGE", 1408))

    # Concurrency, bounded-memory streaming PDF rasterization & large-document hardening
    vlm_concurrency: int = field(default_factory=lambda: env_int("VLM_CONCURRENCY", 32))
    page_workers: int = field(default_factory=lambda: env_int("PAGE_WORKERS", 8))
    cpu_workers: int = field(default_factory=lambda: env_int("CPU_WORKERS", 8))
    max_inflight_pages: int = field(default_factory=lambda: env_int("MAX_INFLIGHT_PAGES", 0))
    max_render_edge: int = field(default_factory=lambda: env_int("MAX_RENDER_EDGE", 4096))
    default_dpi: int = field(default_factory=lambda: env_int("DEFAULT_DPI", 220))
    max_pages_per_request: int = field(default_factory=lambda: env_int("MAX_PAGES_PER_REQ", 2000))
    enable_page_fault_isolation: bool = field(default_factory=lambda: env_bool("ENABLE_PAGE_FAULT_ISOLATION", True))
    page_retry_max_edge: int = field(default_factory=lambda: env_int("PAGE_RETRY_MAX_EDGE", 1600))

    # Image preprocessing defaults for two-stage document parsing
    layout_size: tuple[int, int] = (1036, 1036)
    min_image_long_edge: int = field(default_factory=lambda: env_int("MIN_IMAGE_LONG_EDGE", 1680, min_val=0))
    min_image_max_scale: float = field(default_factory=lambda: env_float("MIN_IMAGE_MAX_SCALE", 2.5))
    min_image_short_edge: int = field(default_factory=lambda: env_int("MIN_IMAGE_SHORT_EDGE", 96, min_val=1))
    stage2_max_edge: int = field(default_factory=lambda: env_int("STAGE2_MAX_EDGE", 3584))
    stage2_table_max_edge: int = field(default_factory=lambda: env_int("STAGE2_TABLE_MAX_EDGE", 3584))
    stage2_table_max_pixels: int = field(default_factory=lambda: env_int("STAGE2_TABLE_MAX_PIXELS", 3600000, min_val=0))
    crop_padding: float = field(default_factory=lambda: env_float("CROP_PADDING", 0.0))
    image_format: str = field(default_factory=lambda: env_str("IMAGE_FORMAT", "png", strip=True, lower=True))
    png_compress_level: int = field(default_factory=lambda: env_int("PNG_COMPRESS_LEVEL", 1, min_val=0, max_val=9))
    jpeg_quality: int = field(default_factory=lambda: env_int("JPEG_QUALITY", 95, min_val=75, max_val=98))
    fast_image_jpeg: str = field(default_factory=lambda: env_str("FAST_IMAGE_JPEG", "off", strip=True, lower=True))
    fast_image_jpeg_min_pixels: int = field(default_factory=lambda: env_int("FAST_IMAGE_JPEG_MIN_PIXELS", 1500000))
    fast_image_jpeg_png_bytes_thresh: int = field(
        default_factory=lambda: env_int("FAST_IMAGE_JPEG_PNG_BYTES_THRESH", 1500000)
    )
    skip_blank_crops: bool = field(default_factory=lambda: env_bool("SKIP_BLANK_CROPS", True))
    enable_loop_retry: bool = field(default_factory=lambda: env_bool("ENABLE_LOOP_RETRY", True))
    enable_script_consistency_guard: bool = field(
        default_factory=lambda: env_bool("ENABLE_SCRIPT_CONSISTENCY_GUARD", True)
    )
    enable_table_reread: bool = field(default_factory=lambda: env_bool("ENABLE_TABLE_REREAD", True))
    enable_borderless_table_rescue: bool = field(
        default_factory=lambda: env_bool("ENABLE_BORDERLESS_TABLE_RESCUE", False)
    )

    # Structured table hierarchy, cell coordinates, 14-class cell types & optional cross-page table merge
    enable_table_semantics: bool = field(default_factory=lambda: env_bool("ENABLE_TABLE_SEMANTICS", True))
    enable_merge_cross_page_tables: bool = field(
        default_factory=lambda: env_bool("ENABLE_MERGE_CROSS_PAGE_TABLES", False)
    )

    # Single-model Test-Time Scaling high-accuracy preset (default False for fast serving)
    enable_tts: bool = field(default_factory=lambda: env_bool("ENABLE_TTS", False))
    tts_formula_enabled: bool = field(default_factory=lambda: env_bool("TTS_FORMULA_ENABLED", True))
    tts_formula_cjk_zoom: bool = field(default_factory=lambda: env_bool("TTS_FORMULA_CJK_ZOOM", True))
    tts_text_enabled: bool = field(default_factory=lambda: env_bool("TTS_TEXT_ENABLED", True))
    tts_text_v32b: bool = field(default_factory=lambda: env_bool("TTS_TEXT_V32B", True))
    tts_table_enabled: bool = field(default_factory=lambda: env_bool("TTS_TABLE_ENABLED", False))
    tts_logprob_gated: bool = field(default_factory=lambda: env_bool("TTS_LOGPROB_GATED", True))
    tts_text_logprob_thresh: float = field(default_factory=lambda: env_float("TTS_TEXT_LOGPROB_THRESH", -0.38))
    tts_text_lowconf_ratio: float = field(default_factory=lambda: env_float("TTS_TEXT_LOWCONF_RATIO", 0.10))
    tts_table_logprob_thresh: float = field(default_factory=lambda: env_float("TTS_TABLE_LOGPROB_THRESH", -0.18))
    tts_table_max_edge: int = field(default_factory=lambda: env_int("TTS_TABLE_MAX_EDGE", 2048, min_val=1024))
    tts_table_mega_edge: int = field(default_factory=lambda: env_int("TTS_TABLE_MEGA_EDGE", 2200, min_val=1024))
    tts_table_mega_lp_thresh: float = field(default_factory=lambda: env_float("TTS_TABLE_MEGA_LP_THRESH", -0.12))
    tts_formula_n: int = field(default_factory=lambda: env_int("TTS_FORMULA_N", 4, min_val=2))

    # Generation & HTTP settings
    timeout_sec: float = field(default_factory=lambda: env_float("TIMEOUT_SEC", 300.0))
    vlm_retry_backoff_sec: float = field(default_factory=lambda: env_float("VLM_RETRY_BACKOFF_SEC", 1.5))
    http_keepalive_expiry: float = field(default_factory=lambda: env_float("HTTP_KEEPALIVE_EXPIRY", 60.0))
    temperature: float = field(default_factory=lambda: env_float("TEMPERATURE", 0.0))
    formula_repetition_penalty: float = field(default_factory=lambda: env_float("FORMULA_REPETITION_PENALTY", 1.0))
    loop_retry_repetition_penalty: float = field(
        default_factory=lambda: env_float("LOOP_RETRY_REPETITION_PENALTY", 1.08)
    )
    loop_retry_max_attempts: int = field(
        default_factory=lambda: env_int("LOOP_RETRY_MAX_ATTEMPTS", 2, min_val=1, max_val=3)
    )
    max_tokens_stage1: int = field(default_factory=lambda: env_int("MAX_TOKENS_S1", 6144))
    max_tokens_table: int = field(default_factory=lambda: env_int("MAX_TOKENS_TABLE", 6144))
    max_tokens_formula: int = field(default_factory=lambda: env_int("FORMULA_MAX_TOKENS", 1024, min_val=64))
    max_tokens_text: int = field(default_factory=lambda: env_int("MAX_TOKENS_TEXT", 2048))
    max_tokens_code: int = field(default_factory=lambda: env_int("MAX_TOKENS_CODE", 2048))
    max_tokens_figure: int = field(default_factory=lambda: env_int("MAX_TOKENS_FIGURE", 2048))

    def __post_init__(self) -> None:
        if isinstance(self.fast_image_jpeg, bool):
            self.fast_image_jpeg = "on" if self.fast_image_jpeg else "off"
        else:
            self.fast_image_jpeg = str(self.fast_image_jpeg or "off").strip().lower()
        self.vllm_url = (self.vllm_url or "").strip() or DEFAULT_VLLM_URL
        self.model_name = (self.model_name or DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME
        self.formula_lora_model = (self.formula_lora_model or "").strip()
        self.table_lora_model = (self.table_lora_model or "").strip()
        self.text_lora_model = (self.text_lora_model or "").strip()
        self.layout_lora_model = (self.layout_lora_model or "").strip()
        self.chart_lora_model = (self.chart_lora_model or "").strip()
        self.diagram_lora_model = (self.diagram_lora_model or "").strip()
        if self.chart_tts_mode not in {"off", "clean_heal", "mbr5_det"}:
            self.chart_tts_mode = "clean_heal"
        self.formula_repetition_penalty = max(1.0, float(self.formula_repetition_penalty))
        self.loop_retry_repetition_penalty = max(1.0, float(self.loop_retry_repetition_penalty))
        self.loop_retry_max_attempts = max(1, min(3, int(self.loop_retry_max_attempts)))

    @property
    def effective_max_inflight_pages(self) -> int:
        """Bounded streaming PDF rasterization window: explicit setting or max(page_workers * 2, 16)."""
        if self.max_inflight_pages > 0:
            return self.max_inflight_pages
        return max(max(1, self.page_workers) * 2, 16)

    @property
    def figure_specialists_active(self) -> bool:
        """True when at least one Multi-LoRA figure specialist (chart or diagram) is enabled."""
        if not (self.chart_lora_model or self.diagram_lora_model):
            return False
        if self.enable_figure_specialists is False:
            return False
        return True
