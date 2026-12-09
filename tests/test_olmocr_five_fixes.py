"""Comprehensive unit tests for the 5 pure-1.2B engine fixes (zero clean-PDF regression)."""

from __future__ import annotations

import asyncio

from PIL import Image, ImageDraw

from uzhi_ocr.client import UzhiOCRClient, is_blank_crop
from uzhi_ocr.config import UzhiOCRConfig
from uzhi_ocr.protocol import (
    BlockLogprobStats,
    LayoutBlock,
    accept_logprob_text_candidate,
    accept_missed_borderless_table_rescue,
    compute_table_signature,
    detect_missed_borderless_table_regions,
    format_block_content,
    normalize_display_formula_hygiene,
    normalize_inline_math,
)
from uzhi_ocr.script_guard import (
    detect_degenerate_loop,
    detect_spurious_hangul_leakage,
    evaluate_page_script_guard,
    has_residual_markup,
)


def _draw_multiline_crop(
    w: int, h: int, pitch: int, *, bg: tuple[int, int, int] = (255, 255, 255)
) -> Image.Image:
    img = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(img)
    y = 6
    while y + 4 < h - 4:
        for x in range(10, w - 12, 9):
            dr.rectangle((x, y, x + 5, y + max(3, pitch // 2)), fill=(15, 15, 15))
        y += pitch
    return img


def test_fix1b_blank_crop_keeps_sparse_ink_and_skips_uniform_blank() -> None:
    pure_white = Image.new("RGB", (300, 40), (255, 255, 255))
    assert is_blank_crop(pure_white) is True

    # Uniform cream paper with zero ink is still blank
    cream = Image.new("RGB", (300, 40), (242, 239, 232))
    assert is_blank_crop(cream) is True

    # Sparse tiny symbol (e.g. "(7)" on a wide 400x40 strip: stddev < 1.5, but real dark ink exists!)
    sparse = Image.new("RGB", (400, 40), (255, 255, 255))
    dr = ImageDraw.Draw(sparse)
    dr.rectangle((18, 16, 22, 21), fill=(40, 40, 40))
    assert is_blank_crop(sparse) is False


def test_fix1c_box_leak_and_numeric_loop_detected() -> None:
    leaked = "<box:0012-556 " + " ".join(["0012-556"] * 20)
    assert has_residual_markup(leaked, "text") is True
    assert detect_degenerate_loop(" ".join(["0012-556"] * 12), "text") == "degenerate_loop"
    # Short numeric code spans (< 40 chars) stay untouched (0% FP)
    assert detect_degenerate_loop(" ".join(["12-3"] * 8), "text") is None


def test_fix1c_spurious_hangul_guard_catches_leak_and_preserves_genuine_korean() -> None:
    # 1. Localized Korean hallucination on an English chemistry catalog page -> CAUGHT!
    en_texts = [
        f"Acid Chlorides Trifluoroacetyl chloride compound sample number {i + 100} specification"
        for i in range(10)
    ]
    en_texts.append('"의대 증원 \'찬성\' 댓글 달아라"…연세대 보건행정학부 과제 논란')
    en_texts.append('"의대 증원 \'찬성\' 댓글 달아라"…연세대 보건행정학부 과제 논란')
    en_types = ["text"] * len(en_texts)
    en_lps = [None] * 10 + [
        BlockLogprobStats(mean_logprob=-0.35, low_conf_ratio=0.12, num_tokens=24),
        BlockLogprobStats(mean_logprob=-0.35, low_conf_ratio=0.12, num_tokens=24),
    ]
    suspects, _ = evaluate_page_script_guard(en_texts, en_types, logprob_stats=en_lps)
    assert suspects.get(10) == "spurious_hangul_leakage"
    assert suspects.get(11) == "spurious_hangul_leakage"

    # 2. Genuine Korean page -> 0% FP!
    kr_texts = [
        "제1장 연구 배경 및 목적",
        "본 연구는 한국어 문서 인식 시스템의 정확도를 평가하기 위한 실험 결과를 제시한다. Transformer 모델을 기반으로 한다.",
        "실험 결과는 표 1과 같으며, 기존 방법 대비 평균 3.5%의 성능 향상을 보였다.",
        "결론적으로 제안된 알고리즘은 다양한 레이아웃에서 안정적으로 동작한다.",
    ]
    kr_suspects, _ = evaluate_page_script_guard(kr_texts, ["title", "text", "text", "text"])
    assert kr_suspects == {}, f"Genuine Korean page must have 0% FP, got {kr_suspects}"

    # 3. Genuine Korean-English bilingual academic page -> 0% FP!
    bi_texts = [
        "Abstract / 초록",
        "This paper studies optical character recognition for Korean and English mixed documents in enterprise settings.",
        "본 논문은 한국어와 영어가 혼재된 기업 문서의 광학 문자 인식 성능을 분석합니다.",
        "실험 데이터셋은 총 200개의 페이지로 구성되어 있으며 다양한 표와 수식을 포함합니다.",
        "평가 지표로는 TEDS와 편집 거리를 사용하며 모든 실험은 동일 조건에서 수행되었습니다.",
        "제안 기법은 기존 베이스라인 대비 높은 정확도를 달성하였다.",
    ]
    bi_suspects, _ = evaluate_page_script_guard(bi_texts, ["title"] + ["text"] * 5)
    assert bi_suspects == {}, f"Genuine Korean-English bilingual page must have 0% FP, got {bi_suspects}"

    assert detect_spurious_hangul_leakage("Hello world", page_is_non_hangul=True) is None
    assert detect_spurious_hangul_leakage("한국어 텍스트", page_is_non_hangul=False) is None

    # Guard against truncating long text even when orig has minor syntax flaw
    long_orig = (
        "This is a long archival paragraph with a stray $ sign that spans well over "
        "one hundred and twenty characters of genuine transcribed historical text."
    )
    short_stub = "This is a short stub."
    assert (
        accept_logprob_text_candidate(
            long_orig,
            BlockLogprobStats(mean_logprob=-0.50, low_conf_ratio=0.15, num_tokens=30),
            short_stub,
            BlockLogprobStats(mean_logprob=-0.10, low_conf_ratio=0.0, num_tokens=6),
        )
        is False
    )


# =============================================================================
# Fix #3: Deterministic KaTeX-Safe LaTeX & Inline-Math Hygiene
# =============================================================================


def test_fix3_display_formula_trailing_punct_and_safety_guards() -> None:
    assert normalize_display_formula_hygiene(r"x^2 + y^2 = r^2.") == r"x^2 + y^2 = r^2"
    assert normalize_display_formula_hygiene(r"\frac{dy}{dx} + xy = 2y,") == r"\frac{dy}{dx} + xy = 2y"
    assert normalize_display_formula_hygiene(r"a + b = 1\;;") == r"a + b = 1"

    # Detached right-margin \left(74\right) stripped in sanitize_latex + trailing comma cleaned
    raw_eq = (
        r"$$\vec{a}_{1} = \left(0, \frac{n}{2}\right),\;\vec{a}_{2} = (1, \gamma),"
        r"\;\text{with } 0 \leq \gamma < \frac{n}{2},\;\left(74\right)$$"
    )
    out = format_block_content("equation", raw_eq)
    assert "(74)" not in out
    assert not out.endswith(",")

    # CRITICAL SAFETY GUARDS: decimals, ellipses, \right., cases/array MUST stay untouched!
    assert normalize_display_formula_hygiene(r"\pi \approx 3.14") == r"\pi \approx 3.14"
    assert normalize_display_formula_hygiene(r"1 + 2 + \dots") == r"1 + 2 + \dots"
    assert normalize_display_formula_hygiene(r"a_1, a_2, ...") == r"a_1, a_2, ..."
    assert normalize_display_formula_hygiene(r"\left\{ \begin{array}{l} x = 1 \\ y = 2 \end{array} \right.") == (
        r"\left\{ \begin{array}{l} x = 1 \\ y = 2 \end{array} \right."
    )
    assert normalize_display_formula_hygiene(r"\begin{cases} x, & x > 0 \\ -x, & x \le 0 \end{cases}") == (
        r"\begin{cases} x, & x > 0 \\ -x, & x \le 0 \end{cases}"
    )


def test_fix3_bare_glue_words_and_inline_math_hygiene() -> None:
    assert normalize_display_formula_hygiene(r"x = y,\quad for \; k = 1") == r"x = y,\quad \text{for }\; k = 1"
    assert (
        normalize_display_formula_hygiene(r"a_1 = 0,\quad with0 \leq \gamma")
        == r"a_1 = 0,\quad \text{with }0 \leq \gamma"
    )
    assert normalize_display_formula_hygiene(r"x = y,\quad \text{for } k = 1") == r"x = y,\quad \text{for } k = 1"
    assert normalize_display_formula_hygiene(r"x = y,\quad \forall k \ge 1") == r"x = y,\quad \forall k \ge 1"

    # Split adjacent inline math spans around glue word merged cleanly
    merged = normalize_inline_math(r"${x}_t = \arg(z_t) + 2\pi m, \;$ when $\; |z_t| = 1.$")
    assert r"\text{when }" in merged and merged.count("$") == 2 and not merged.endswith(".$")

    # Ordinary prose with two independent inline variables MUST NOT merge!
    prose = "We set $x = 1$ when $y = 2$ in the experiment."
    assert normalize_inline_math(prose).count("$") == 4

    # Bare Unicode math tensor operator outside $...$ wrapped cleanly
    uni = normalize_inline_math(r"The operator (1 ⊗ \Delta_w) acts on the space.")
    assert r"$(1 \otimes \Delta_w)$" in uni


# =============================================================================
# Fix #4: Borderless Missed-Table Stage-1 Rescue (0% FP on Prose / TOC)
# =============================================================================


def test_fix4_borderless_leader_table_detected_and_prose_toc_rejected() -> None:
    page = Image.new("RGB", (1200, 1600), (255, 255, 255))
    tbl_blocks = [
        LayoutBlock("text", (0.10, 0.15, 0.85, 0.18), 0, "1 qualifying child ..... $6,330 11,610"),
        LayoutBlock("text", (0.10, 0.19, 0.85, 0.22), 0, "2 or more qualifying children ..... $8,890 11,610"),
        LayoutBlock("text", (0.10, 0.23, 0.85, 0.26), 0, "No qualifying children ..... $4,220 5,280"),
    ]
    regs = detect_missed_borderless_table_regions(page, tbl_blocks)
    assert len(regs) == 1 and regs[0]["reason"] == "borderless_leader_table"

    # Single-page-number TOC must NOT trigger!
    toc_blocks = [
        LayoutBlock("text", (0.10, 0.15, 0.85, 0.18), 0, "Chapter 1 Introduction .................... 1"),
        LayoutBlock("text", (0.10, 0.19, 0.85, 0.22), 0, "Chapter 2 Related Work .................... 15"),
        LayoutBlock("text", (0.10, 0.23, 0.85, 0.26), 0, "Chapter 3 Methodology ..................... 32"),
    ]
    assert detect_missed_borderless_table_regions(page, toc_blocks) == []

    # Normal prose paragraphs must NOT trigger!
    prose_blocks = [
        LayoutBlock(
            "text",
            (0.10, 0.15, 0.85, 0.25),
            0,
            "This is a normal paragraph with multiple sentences. It describes results in 2024. Another sentence follows here.",
        ),
        LayoutBlock(
            "text",
            (0.10, 0.26, 0.85, 0.36),
            0,
            "Second paragraph continues the narrative cleanly. No tabular structure exists here. End of section.",
        ),
        LayoutBlock(
            "text",
            (0.10, 0.37, 0.85, 0.47),
            0,
            "Third paragraph concludes the discussion. Values like 100 are just prose. Everything is fine.",
        ),
    ]
    assert detect_missed_borderless_table_regions(page, prose_blocks) == []

    # Acceptance gate validates rectangular HTML & numeric preservation
    cand_html = (
        "<table><tr><td>1 qualifying child</td><td>$6,330</td><td>11,610</td></tr>"
        "<tr><td>2 or more qualifying children</td><td>$8,890</td><td>11,610</td></tr>"
        "<tr><td>No qualifying children</td><td>$4,220</td><td>5,280</td></tr></table>"
    )
    cand_sig = compute_table_signature(cand_html)
    assert accept_missed_borderless_table_rescue([b.content for b in tbl_blocks], cand_html, cand_sig) is True

    bad_html = "<table><tr><td>only one col</td></tr><tr><td>missing nums</td></tr></table>"
    assert (
        accept_missed_borderless_table_rescue(
            [b.content for b in tbl_blocks], bad_html, compute_table_signature(bad_html)
        )
        is False
    )


# =============================================================================
# End-to-End Stage-1 <box: Loop Retry Integration Check (Mocked VLM, CPU-only)
# =============================================================================


def test_fix1c_client_stage1_box_loop_retry_recovers_layout() -> None:
    cfg = UzhiOCRConfig(vllm_url="http://127.0.0.1:9999/v1", enable_tts=False)
    client = UzhiOCRClient(cfg)

    calls: list[str] = []

    async def fake_call_vlm_detailed(http, sem, img, prompt, *, channel_pool=None, **kwargs):
        ch = channel_pool or "text"
        calls.append(ch)
        if ch == "layout" and len(calls) == 1:
            return "<box:0012-556 " + " ".join(["0012-556"] * 30), BlockLogprobStats(), "length"
        if ch == "layout":
            return "<box:50 50 950 200><label:text><up>", BlockLogprobStats(), "stop"
        return "Recovered clean heading text.", BlockLogprobStats(mean_logprob=-0.05, num_tokens=5), "stop"

    client._call_vlm_detailed_async = fake_call_vlm_detailed  # type: ignore[method-assign]
    page = _draw_multiline_crop(600, 800, pitch=18)

    async def _run():
        http, sem = client._get_async_resources()
        try:
            return await client.parse_page_async(page, http=http, sem=sem)
        finally:
            await client.aclose()

    _, blocks = asyncio.run(_run())
    counters = client.get_metrics()["counters"]
    assert counters["stage1_loop_retry"] == 1
    assert counters["stage1_loop_retry_recovered"] == 1
    assert len(blocks) == 1 and "Recovered clean heading text." in blocks[0].content
