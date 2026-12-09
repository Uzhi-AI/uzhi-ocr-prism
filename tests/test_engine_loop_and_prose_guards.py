"""Unit tests for the 3 general production engine guards in uzhi-ocr-prism:
1. Never blanking large/sole blocks or tables to empty on unrecovered degenerate loops
2. General sparse multi-sentence prose-table demotion (with 0% financial/data table FP)
3. Short-period (4-12 char, >=12 consecutive repeats) degenerate loop detection & truncation
"""

from __future__ import annotations

import asyncio
from collections import Counter

from PIL import Image, ImageDraw

from uzhi_ocr.client import UzhiOCRClient
from uzhi_ocr.config import UzhiOCRConfig
from uzhi_ocr.protocol import (
    LayoutBlock,
    demote_unruled_single_col_prose_table,
    find_short_period_loop_span,
    has_degenerate_loop,
    truncate_degenerate_loop,
)
from uzhi_ocr.script_guard import detect_degenerate_loop


def test_short_period_loop_detection_truncation_and_zero_fp() -> None:
    looped = "1) Trigonometry Ratios: Sine = Opp / Hyp; tine = 0" + (" / - 0" * 30)
    span = find_short_period_loop_span(looped)
    assert span is not None
    assert has_degenerate_loop(looped, "text") is True
    assert detect_degenerate_loop(looped, "text") == "degenerate_loop"

    cleaned = truncate_degenerate_loop(looped, "text")
    assert len(cleaned) < 90
    assert cleaned.startswith("1) Trigonometry Ratios:")
    assert find_short_period_loop_span(cleaned) is None
    assert detect_degenerate_loop(cleaned, "text") is None

    # Markdown table separators and TOC dot leaders MUST NOT false-positive
    md_sep = "| Col A | Col B |\n" + ("|-----" * 20) + "|\n| 1 | 2 |"
    toc_dots = "Chapter 1 Introduction " + ("....." * 20) + " 12\nChapter 2 Methods " + ("....." * 20) + " 35"
    assert find_short_period_loop_span(md_sep) is None
    assert find_short_period_loop_span(toc_dots) is None
    assert truncate_degenerate_loop(toc_dots, "text") == toc_dots


def test_table_loop_truncation_and_no_page_blanking_in_script_guard() -> None:
    clean_prefix = (
        "<table>"
        "<tr><td>Name</td><td>John Doe</td><td>Role</td><td>Engineer</td></tr>"
        "<tr><td>Location</td><td>Seattle</td><td>Year</td><td>2024</td></tr>"
    )
    runaway_table = clean_prefix + ("<tr><td>Skill</td><td>Python</td><td>Level</td><td>Expert</td></tr>" * 15) + "</table>"
    assert detect_degenerate_loop(runaway_table, "table") == "degenerate_loop"

    trunc = truncate_degenerate_loop(runaway_table, "table")
    assert "<table" in trunc.lower() and "</table>" in trunc.lower()
    assert "John Doe" in trunc and "Seattle" in trunc
    assert trunc.count("Python") <= 2
    assert detect_degenerate_loop(trunc, "table") is None

    cfg = UzhiOCRConfig()
    client = UzhiOCRClient(cfg)
    page = Image.new("RGB", (600, 800), (255, 255, 255))
    try:
        blk = LayoutBlock("table", (0.05, 0.05, 0.95, 0.95), 0, runaway_table)
        out = asyncio.run(client._apply_script_consistency_guard_async(None, None, page, [blk]))  # type: ignore[arg-type]
        assert len(out) == 1
        assert "John Doe" in out[0].content
        assert "</table>" in out[0].content.lower()
        assert detect_degenerate_loop(out[0].content, "table") is None
    finally:
        page.close()
        client.close()


def test_general_sparse_prose_table_demotion_zero_financial_fp() -> None:
    crop = Image.new("RGB", (500, 300), (255, 255, 255))
    draw = ImageDraw.Draw(crop)
    draw.rectangle((10, 10, 490, 290), outline=(20, 20, 20), width=3)

    long_para = (
        "And today, whenever the term authentic is used to describe our work, I take it as a tremendous "
        "compliment because it reflects decades of dedication. We learned early on that clarity, honesty, "
        "and rigor matter far more than fleeting appearances. Every single day brings a new opportunity "
        "to serve our community with integrity and grace! Do we always get everything right on the first try? "
        "Of course not, yet we keep improving."
    )
    assert len(long_para) > 300

    try:
        prose_html = (
            f"<table><tr><td>{long_para}</td><td></td></tr>"
            "<tr><td>She spoke with quiet resolve about the path ahead.</td><td></td></tr></table>"
        )
        m: Counter[str] = Counter()
        demoted = demote_unruled_single_col_prose_table(
            crop, LayoutBlock("table", (0.05, 0.05, 0.95, 0.90), 0, prose_html), metrics=m
        )
        assert demoted.block_type == "text"
        assert "<table" not in demoted.content.lower()
        assert "tremendous compliment" in demoted.content
        assert m["sparse_prose_table_demoted"] == 1

        # Financial 2-col table WITH a long footnote cell (>=15% numeric) -> MUST NOT demote!
        fin_html = (
            "<table>"
            "<tr><td>Cash and Equivalents</td><td>$1,234,567.89</td></tr>"
            "<tr><td>Accounts Receivable</td><td>$456,789.00</td></tr>"
            f"<tr><td>Accounting Policy Note</td><td>{long_para}</td></tr>"
            "</table>"
        )
        fin_blk = LayoutBlock("table", (0.05, 0.05, 0.95, 0.90), 0, fin_html)
        kept_fin = demote_unruled_single_col_prose_table(crop, fin_blk)
        assert kept_fin.block_type == "table" and kept_fin.content == fin_html

        # 3-column table with long prose -> MUST NOT demote!
        wide_html = f"<table><tr><td>ID</td><td>Summary</td><td>Author</td></tr><tr><td>A1</td><td>{long_para}</td><td>Smith</td></tr></table>"
        wide_blk = LayoutBlock("table", (0.05, 0.05, 0.95, 0.90), 0, wide_html)
        kept_wide = demote_unruled_single_col_prose_table(crop, wide_blk)
        assert kept_wide.block_type == "table" and kept_wide.content == wide_html
    finally:
        crop.close()
