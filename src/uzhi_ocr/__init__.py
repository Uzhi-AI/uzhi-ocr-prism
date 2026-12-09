"""Uzhi-OCR (KingdomAI / 优智科技): Compact Apache-2.0 Unified Two-Stage Document Parsing VLM & Serving SDK."""

from __future__ import annotations

from uzhi_ocr.client import UzhiOCRClient, is_blank_crop
from uzhi_ocr.config import UzhiOCRConfig
from uzhi_ocr.protocol import (
    NATIVE_PROMPTS,
    BlockLogprobStats,
    LayoutBlock,
    accept_missed_borderless_table_rescue,
    blocks_to_artifacts,
    compute_table_signature,
    demote_unruled_single_col_prose_table,
    detect_missed_borderless_table_regions,
    find_numeric_repetition_or_counter_loop,
    normalize_display_formula_hygiene,
    normalize_inline_math,
    parse_figure_specialist_output,
    parse_html_grids,
    split_stacked_display_equations,
    validate_and_repair_mermaid,
)
from uzhi_ocr.script_guard import (
    build_script_faithful_retry_prompt,
    count_script_chars,
    detect_degenerate_loop,
    detect_spurious_hangul_leakage,
    evaluate_page_script_guard,
    has_coherent_bilingual_cjk,
    has_residual_markup,
    infer_page_dominant_non_cjk,
    is_unreadable_sentinel,
    needs_script_consistency_retry,
    strip_residual_markup,
)
from uzhi_ocr.table_semantics import (
    extract_structured_tables,
    extract_structured_tables_from_content_list,
    merge_cross_page_tables,
    parse_html_table_semantics,
    project_cell_bboxes,
)

__version__ = "3.2.3"

__all__ = [
    "__version__",
    "UzhiOCRClient",
    "UzhiOCRConfig",
    "is_blank_crop",
    "BlockLogprobStats",
    "LayoutBlock",
    "NATIVE_PROMPTS",
    "accept_missed_borderless_table_rescue",
    "blocks_to_artifacts",
    "compute_table_signature",
    "demote_unruled_single_col_prose_table",
    "detect_missed_borderless_table_regions",
    "find_numeric_repetition_or_counter_loop",
    "normalize_display_formula_hygiene",
    "normalize_inline_math",
    "parse_figure_specialist_output",
    "parse_html_grids",
    "split_stacked_display_equations",
    "validate_and_repair_mermaid",
    "parse_html_table_semantics",
    "project_cell_bboxes",
    "extract_structured_tables",
    "extract_structured_tables_from_content_list",
    "merge_cross_page_tables",
    "build_script_faithful_retry_prompt",
    "count_script_chars",
    "detect_degenerate_loop",
    "detect_spurious_hangul_leakage",
    "evaluate_page_script_guard",
    "has_coherent_bilingual_cjk",
    "has_residual_markup",
    "infer_page_dominant_non_cjk",
    "is_unreadable_sentinel",
    "needs_script_consistency_retry",
    "strip_residual_markup",
]
