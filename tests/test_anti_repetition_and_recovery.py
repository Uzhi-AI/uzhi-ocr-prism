"""Unit tests for enhanced degenerate-loop detection, progressive retry escalation,
deterministic loop-tail truncation recovery, and zero-false-positive math/table guards."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from PIL import Image

from uzhi_ocr.client import UzhiOCRClient
from uzhi_ocr.config import UzhiOCRConfig
from uzhi_ocr.protocol import (
    BlockLogprobStats,
    LayoutBlock,
    has_degenerate_loop,
    has_verbatim_hallucination,
    truncate_degenerate_loop,
)


def _build_b3_empirical_hallucination() -> str:
    """Reproduce the exact `scan_handwriting_formula_seal_page1.png` B[3] VLM loop hallucination."""
    prefix = (
        r"\begin{verbatim} 公式区：E = mc^2，R = \frac{x}{y}， $\sum_{i=1}^{n} a_i$ 。"
        r"在物理学中，牛顿第二定律描述了力与质量成反比关系： $F = ma$ ，其中 $F$ 是作用在物体上的合外力（以牛顿为单位），"
        r" $m$ 是物体的质量（以千克为单位），而 $a$ 则是物体的加速度（以米每二次方秒）。"
        r"这个公式揭示了力与质量成反比关系： $F = mgh$ 。"
        r"在数学分析中，对于一个运动物体运动的情况，其质量保持不变： $g = \frac{F}{mgh}$ ，"
        r"其中 $g$ 是重力加速度（以米每二次方秒）； $h$ 是初始高度（以米每二次方秒）； "
        r"$m$ 是物体的质量（以米每二次方秒）； $\ddot{a}$ 是加速度（以米每二次方秒）； "
        r"$\ddot{b}$ 是加速度（以米每二次方秒）； "
    )
    cycle = (
        r"$\ddot{c}$ 是物体的加速度（以米每二次方秒）； "
        r"$\ddot{a}$ 是物体的加速度（以米每二次方秒）； "
        r"$\ddot{b}$ 是物体的加速度（以米每二次方秒）； "
    )
    return prefix + (cycle * 30) + r"$\ddot{a}"


def test_b3_verbatim_and_incrementing_loop_detected_and_truncated():
    hallucinated = _build_b3_empirical_hallucination()
    assert len(hallucinated) > 2500

    for btype in ("text", "formula", "equation", "display_formula"):
        assert has_verbatim_hallucination(hallucinated, btype) is True
        assert has_degenerate_loop(hallucinated, btype) is True

        cleaned = truncate_degenerate_loop(hallucinated, btype)
        assert r"\begin{verbatim}" not in cleaned
        assert r"\end{verbatim}" not in cleaned
        assert "公式区：E = mc^2" in cleaned
        assert len(cleaned) < 600
        assert has_degenerate_loop(cleaned, btype) is False


def test_non_repeating_incrementing_variable_and_number_templates_caught():
    # Purely incrementing letters a..j (zero exact repeated clauses!)
    inc_letters = "；".join(
        rf" $\ddot{{{ch}}}$ 是物体的加速度（以米每二次方秒）" for ch in "abcdefghij"
    )
    assert has_degenerate_loop(inc_letters, "text") is True
    assert has_degenerate_loop(inc_letters, "formula") is True
    cleaned_letters = truncate_degenerate_loop(inc_letters, "text")
    assert r"\ddot{a}" in cleaned_letters
    assert r"\ddot{e}" not in cleaned_letters
    assert has_degenerate_loop(cleaned_letters, "text") is False

    # Incrementing Greek symbols
    greeks = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta")
    inc_greek = "；".join(rf" $\{g}$ 是系统中的重力加速度参数（单位米每秒）" for g in greeks)
    assert has_degenerate_loop(inc_greek, "text") is True
    assert has_degenerate_loop(truncate_degenerate_loop(inc_greek, "text"), "text") is False

    # English incrementing variable descriptions
    inc_en = "\n".join(
        f"where $x_{i}$ denotes the acceleration component along axis {i} in meters per second squared"
        for i in range(1, 8)
    )
    assert has_degenerate_loop(inc_en, "text") is True
    cleaned_en = truncate_degenerate_loop(inc_en, "text")
    assert "$x_1$" in cleaned_en and "$x_5$" not in cleaned_en
    assert has_degenerate_loop(cleaned_en, "text") is False

    # Comma-separated incrementing clauses
    inc_comma = "，".join(
        rf"其中 ${ch}$ 是物体的加速度（以米每二次方秒）" for ch in "abcdefg"
    )
    assert has_degenerate_loop(inc_comma, "text") is True
    assert has_degenerate_loop(truncate_degenerate_loop(inc_comma, "text"), "text") is False


def test_verbatim_hallucination_and_formula_prose_guards():
    # Short closed verbatim hallucination mixing inline math + Chinese prose in a text block
    closed_verbatim_hall = (
        r"\begin{verbatim} 公式区：E = mc^2，R = \frac{x}{y}, $$\sum_{i=1}^{n} a_i$$ "
        r"在物理学中，牛顿第二定律描述了力与质量成反比关系：$$F = ma$$。 \end{verbatim}"
    )
    assert has_verbatim_hallucination(closed_verbatim_hall, "text") is True
    assert has_degenerate_loop(closed_verbatim_hall, "text") is True

    # Formula block with verbatim is always illegal
    assert has_verbatim_hallucination(r"\begin{verbatim} E = mc^2 \end{verbatim}", "formula") is True
    assert has_degenerate_loop(r"\begin{verbatim} E = mc^2 \end{verbatim}", "display_formula") is True

    # Formula block with runaway multi-sentence Chinese explanatory prose
    formula_prose = (
        r"E = mc^2 。在物理学中，牛顿第二定律描述了作用在物体上的合外力与物体质量和加速度之间的关系，"
        r"这是经典力学中最基础的核心原理之一。在数学分析中，当一个运动物体的质量在参考系内保持不变时，"
        r"可以通过对位移向量求二阶导数来计算系统的动力学演化轨迹。"
    )
    assert has_degenerate_loop(formula_prose, "formula") is True
    cleaned_fp = truncate_degenerate_loop(formula_prose, "formula")
    assert cleaned_fp == "E = mc^2"
    assert has_degenerate_loop(cleaned_fp, "formula") is False

    # Legitimate code block and plain ASCII verbatim snippet MUST NOT false-positive
    plain_verbatim = "\\begin{verbatim}\nfor i in range(5):\n    print(i)\n\\end{verbatim}"
    assert has_verbatim_hallucination(plain_verbatim, "code") is False
    assert has_verbatim_hallucination(plain_verbatim, "text") is False
    assert has_degenerate_loop(plain_verbatim, "text") is False


def test_zero_false_positives_on_valid_matrices_piecewise_aligned_and_tables():
    # 1. Valid 8x4 indexed matrix (normalized rows look identical!)
    matrix_8x4 = (
        "\\begin{bmatrix}\n"
        + " \\\\\n".join(f"a_{{{r}1}} & a_{{{r}2}} & a_{{{r}3}} & a_{{{r}4}}" for r in range(1, 9))
        + "\n\\end{bmatrix}"
    )
    assert has_degenerate_loop(matrix_8x4, "equation") is False
    assert has_degenerate_loop(matrix_8x4, "display_formula") is False

    # 2. Valid 6x4 constant-row matrix (exact repeated row substrings)
    const_matrix = (
        "\\begin{pmatrix}\n"
        + " \\\\\n".join(["0 & 0 & 0 & 1"] * 6)
        + "\n\\end{pmatrix}"
    )
    assert has_degenerate_loop(const_matrix, "equation") is False

    # 3. Valid 6-branch piecewise function (cases)
    piecewise = (
        "f(x) = \\begin{cases}\n"
        + " \\\\\n".join(f"a_{i} x + b_{i}, & x \\in [{i - 1}, {i})" for i in range(1, 7))
        + "\n\\end{cases}"
    )
    assert has_degenerate_loop(piecewise, "formula") is False

    # 4. Valid Chinese piecewise function with short \text{} conditions
    cn_piecewise = (
        "g(x) = \\begin{cases}\n"
        + " \\\\\n".join(rf"\frac{{x^{i}}}{{{i}!}}, & \text{{当 }} x = {i} \text{{ 时}}" for i in range(1, 7))
        + "\n\\end{cases}"
    )
    assert has_degenerate_loop(cn_piecewise, "display_formula") is False

    # 5. Valid 7-line aligned derivation
    aligned = (
        "\\begin{aligned}\n"
        + " \\\\\n".join(
            rf"\frac{{\partial u_{i}}}{{\partial t}} + \sum_{{j=1}}^{{n}} c_{{{i}j}} u_j &= f_{i}(t)"
            for i in range(1, 8)
        )
        + "\n\\end{aligned}"
    )
    assert has_degenerate_loop(aligned, "equation") is False

    # 6. Valid Chinese display formula with \text{}
    cn_formula = r"\text{归母净利润率} = \frac{\text{归属于母公司所有者的净利润}}{\text{营业总收入}} \times 100\%"
    assert has_degenerate_loop(cn_formula, "formula") is False

    # 7. Valid 20-row financial HTML & OTSL tables
    html_table = (
        "<table>"
        "<tr><td>年度</td><td>营业收入(万元)</td><td>同比增长</td></tr>"
        + "".join(f"<tr><td>{2005 + i}年</td><td>{1000 + i * 50}.00</td><td>+{5 + (i % 4)}.2%</td></tr>" for i in range(20))
        + "</table>"
    )
    assert has_degenerate_loop(html_table, "table") is False

    otsl_table = "<ched>项目<ched>2024年<ched>2023年<nl>" + "".join(
        f"<fcel>科目{i}<fcel>{1000 + i}.00<fcel>{900 + i}.00<nl>" for i in range(20)
    )
    assert has_degenerate_loop(otsl_table, "table") is False

    # 8. Valid 6-year concise financial text summary
    fin_summary = "\n".join(f"{i}) {2019 + i}年：{100 + i * 20}万元" for i in range(1, 7))
    assert has_degenerate_loop(fin_summary, "text") is False


def test_progressive_retry_escalation_and_deterministic_truncation_in_client():
    hallucinated = _build_b3_empirical_hallucination()
    page = Image.new("RGB", (1200, 1600), (255, 255, 255))
    for x in range(100, 800):
        for y in range(545, 575):
            page.putpixel((x, y), (20, 20, 20))
    blk = LayoutBlock("text", (0.068, 0.339, 0.695, 0.362), 0)

    # Case 1: First pass loops with finish_reason="length", step 1 still loops, step 2 recovers cleanly
    calls: list[dict[str, Any]] = []

    async def _fake_detailed_recover(_http, _sem, _img, _prompt, **kw):
        calls.append(kw)
        idx = len(calls)
        if idx == 1:
            return hallucinated, BlockLogprobStats(), "length"
        if idx == 2:
            return hallucinated, BlockLogprobStats(), "length"
        return r"公式区：E = mc^2，R = \\frac{x}{y}, \\sum_{i=1}^{n} a_i", BlockLogprobStats(), "stop"

    client = UzhiOCRClient(UzhiOCRConfig(skip_blank_crops=False))
    client._call_vlm_detailed_async = _fake_detailed_recover  # type: ignore[method-assign]
    try:
        out = asyncio.run(client._recognize_block_async(None, None, page, blk))  # type: ignore[arg-type]
        metrics = client.get_metrics()
    finally:
        client.close()

    assert len(calls) == 3
    # First pass keeps conservative repetition_penalty=1.0 and narrow-strip 512 token cap
    assert calls[0]["repetition_penalty"] == 1.0
    assert calls[0]["max_tokens"] == 512
    # Step 1 escalates to 1.08 + frequency_penalty >= 0.15 + temperature 0.0
    assert calls[1]["repetition_penalty"] == pytest.approx(1.08)
    assert calls[1]["frequency_penalty"] >= 0.15
    assert calls[1]["temperature_override"] == 0.0
    # Step 2 escalates to 1.15 + frequency_penalty >= 0.25 + temperature 0.1
    assert calls[2]["repetition_penalty"] == pytest.approx(1.15)
    assert calls[2]["frequency_penalty"] >= 0.25
    assert calls[2]["temperature_override"] == 0.1
    assert "牛顿第二定律" not in out.content
    assert r"\begin{verbatim}" not in out.content
    assert "公式区：E = mc^2" in out.content
    assert metrics["counters"]["loop_retries_total"] == 2
    assert metrics["counters"].get("loop_truncations_total", 0) == 0

    # Case 2: All retries still degenerate -> deterministic truncation fallback strips loop tail
    client2 = UzhiOCRClient(UzhiOCRConfig(skip_blank_crops=False))

    async def _fake_always_loop(_http, _sem, _img, _prompt, **_kw):
        return hallucinated, BlockLogprobStats(), "length"

    client2._call_vlm_detailed_async = _fake_always_loop  # type: ignore[method-assign]
    try:
        out2 = asyncio.run(client2._recognize_block_async(None, None, page, blk))  # type: ignore[arg-type]
        metrics2 = client2.get_metrics()
    finally:
        client2.close()

    assert r"\begin{verbatim}" not in out2.content
    assert len(out2.content) < 600
    assert has_degenerate_loop(out2.content, "text") is False
    assert metrics2["counters"]["loop_retries_total"] == 2
    assert metrics2["counters"]["loop_truncations_total"] == 1


def test_formula_first_pass_and_env_config_precedence(monkeypatch: pytest.MonkeyPatch):
    for prefix in ("UZHI_OCR_", "OTHER_OCR_"):
        for suffix in (
            "FORMULA_MAX_TOKENS",
            "MAX_TOKENS_FORMULA",
            "FORMULA_REPETITION_PENALTY",
            "LOOP_RETRY_REPETITION_PENALTY",
        ):
            monkeypatch.delenv(f"{prefix}{suffix}", raising=False)

    # Defaults are zero-intrusion
    cfg_default = UzhiOCRConfig()
    assert cfg_default.max_tokens_formula == 1024
    assert cfg_default.formula_repetition_penalty == 1.0
    assert cfg_default.loop_retry_repetition_penalty == 1.08

    # Unknown env prefixes and deprecated MAX_TOKENS_FORMULA alias are ignored
    monkeypatch.setenv("OTHER_OCR_FORMULA_MAX_TOKENS", "768")
    monkeypatch.setenv("OTHER_OCR_MAX_TOKENS_FORMULA", "768")
    monkeypatch.setenv("UZHI_OCR_MAX_TOKENS_FORMULA", "768")
    assert UzhiOCRConfig().max_tokens_formula == 1024

    # Canonical UZHI_OCR_* controls runtime behavior
    monkeypatch.setenv("UZHI_OCR_FORMULA_MAX_TOKENS", "640")
    monkeypatch.setenv("UZHI_OCR_FORMULA_REPETITION_PENALTY", "1.03")
    monkeypatch.setenv("UZHI_OCR_LOOP_RETRY_REPETITION_PENALTY", "1.10")
    cfg = UzhiOCRConfig()
    assert cfg.max_tokens_formula == 640
    assert cfg.formula_repetition_penalty == pytest.approx(1.03)
    assert cfg.loop_retry_repetition_penalty == pytest.approx(1.10)

    # Verify formula block passes formula_repetition_penalty and max_tokens_formula on first pass
    seen: list[dict[str, Any]] = []

    async def _fake_formula_ok(_http, _sem, _img, _prompt, **kw):
        seen.append(kw)
        return r"E = mc^2", BlockLogprobStats(), "stop"

    page = Image.new("RGB", (800, 400), (255, 255, 255))
    for x in range(100, 700):
        page.putpixel((x, 200), (10, 10, 10))
    f_blk = LayoutBlock("display_formula", (0.1, 0.3, 0.9, 0.7), 0)
    client = UzhiOCRClient(cfg)
    client._call_vlm_detailed_async = _fake_formula_ok  # type: ignore[method-assign]
    try:
        out = asyncio.run(client._recognize_block_async(None, None, page, f_blk))  # type: ignore[arg-type]
    finally:
        client.close()

    assert len(seen) == 1
    assert seen[0]["max_tokens"] == 640
    assert seen[0]["repetition_penalty"] == pytest.approx(1.03)
    assert out.content == "E = mc^2"


def test_narrow_strip_legitimate_length_expands_without_truncation():
    page = Image.new("RGB", (1200, 1600), (255, 255, 255))
    for x in range(100, 800):
        for y in range(545, 575):
            page.putpixel((x, y), (20, 20, 20))
    blk = LayoutBlock("text", (0.068, 0.339, 0.695, 0.362), 0)

    seen_mt: list[int] = []

    async def _fake_dense_strip(_http, _sem, _img, _prompt, **kw):
        seen_mt.append(kw["max_tokens"])
        if len(seen_mt) == 1:
            return "这是一段合法但较长的单行致密合同条款前缀内容，不存在任何复读循环。", BlockLogprobStats(), "length"
        return (
            "这是一段合法但较长的单行致密合同条款前缀内容，不存在任何复读循环，并完整收尾。",
            BlockLogprobStats(),
            "stop",
        )

    client = UzhiOCRClient(UzhiOCRConfig(skip_blank_crops=False))
    client._call_vlm_detailed_async = _fake_dense_strip  # type: ignore[method-assign]
    try:
        out = asyncio.run(client._recognize_block_async(None, None, page, blk))  # type: ignore[arg-type]
    finally:
        client.close()

    assert seen_mt == [512, 2048]
    assert out.content.endswith("并完整收尾。")


def test_numeric_repetition_and_monotonic_counter_loop_guard() -> None:
    """Short numeric repeats and bare monotonic counters are detected & trimmed with zero FP on clean lists/tables."""
    from uzhi_ocr import (
        detect_degenerate_loop,
        find_numeric_repetition_or_counter_loop,
        is_unreadable_sentinel,
    )

    s_unreadable_num = "[UNREADABLE]. " + ("19. " * 40).strip()
    assert is_unreadable_sentinel(s_unreadable_num) is True
    assert has_degenerate_loop(s_unreadable_num, "text") is True
    assert detect_degenerate_loop(s_unreadable_num, "text") == "degenerate_loop"
    assert truncate_degenerate_loop(s_unreadable_num, "text") == "[UNREADABLE]"

    s_101 = " ".join(["101"] * 40)
    assert has_degenerate_loop(s_101, "text") is True
    assert detect_degenerate_loop(s_101, "text") == "degenerate_loop"
    assert truncate_degenerate_loop(s_101, "text") == "101"

    s_dotted = "Heading " + " ".join(f"1.2.{k}." for k in range(3, 28))
    assert find_numeric_repetition_or_counter_loop(s_dotted) is not None
    assert has_degenerate_loop(s_dotted, "text") is True
    assert detect_degenerate_loop(s_dotted, "text") == "degenerate_loop"
    assert truncate_degenerate_loop(s_dotted, "text") == "Heading"

    s_dot_cnt = "Intro. " + " ".join(f"{k}." for k in range(1, 80))
    assert has_degenerate_loop(s_dot_cnt, "text") is True
    assert truncate_degenerate_loop(s_dot_cnt, "text") == "Intro"

    s_colon_cnt = "Label " + " ".join(f"{k}:" for k in range(23, 60))
    assert has_degenerate_loop(s_colon_cnt, "text") is True
    assert truncate_degenerate_loop(s_colon_cnt, "text") == "Label"

    s_bare_cnt = " ".join(str(k) for k in range(3, 67))
    assert has_degenerate_loop(s_bare_cnt, "text") is True
    assert detect_degenerate_loop(s_bare_cnt, "text") == "degenerate_loop"
    assert truncate_degenerate_loop(s_bare_cnt, "text") == "3"

    words = [
        "Introduction", "Background", "Methodology", "Architecture", "Implementation",
        "Evaluation", "Discussion", "Limitations", "Future", "Conclusion",
        "Appendix", "References", "Notation", "Definitions", "Theorems",
        "Proofs", "Lemmas", "Corollaries", "Examples", "Benchmarks",
    ]
    clean_numbered_list = "\n".join(f"{k}. {words[(k - 1) % len(words)]} details for entry {k}." for k in range(1, 21))
    assert has_degenerate_loop(clean_numbered_list, "text") is False
    assert detect_degenerate_loop(clean_numbered_list, "text") is None

    clean_dotted_outline = "\n".join(f"1.2.{k}. {words[(k - 1) % len(words)]} overview" for k in range(1, 16))
    assert has_degenerate_loop(clean_dotted_outline, "text") is False
    assert detect_degenerate_loop(clean_dotted_outline, "text") is None

    clean_calendar_strip = " ".join(str(d) for d in range(1, 32))
    assert has_degenerate_loop(clean_calendar_strip, "text") is False
    assert detect_degenerate_loop(clean_calendar_strip, "text") is None

    clean_html_num_table = "<table><tr>" + "".join(f"<td>{k}</td>" for k in range(1, 30)) + "</tr></table>"
    assert has_degenerate_loop(clean_html_num_table, "table") is False
    assert detect_degenerate_loop(clean_html_num_table, "table") is None


def test_nondestructive_table_rescue_and_good_table_guard() -> None:
    from PIL import ImageDraw

    def _make_tbl_page() -> Image.Image:
        img = Image.new("RGB", (500, 320), (220, 220, 215))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 40, 460, 280], outline=(30, 30, 30), width=2)
        draw.line([40, 120, 460, 120], fill=(30, 30, 30), width=2)
        draw.line([250, 40, 250, 280], fill=(30, 30, 30), width=2)
        return img

    page = _make_tbl_page()
    good_html = (
        "<table><tr><td>Item</td><td>Val</td></tr>"
        "<tr><td>Alpha</td><td>10</td></tr>"
        "<tr><td>Beta</td><td>20</td></tr></table>"
    )
    blk = LayoutBlock(
        "table",
        (0.08, 0.12, 0.92, 0.88),
        0,
        "",
        polygon_px=((40.0, 38.0), (460.0, 42.0), (458.0, 282.0), (38.0, 278.0)),
    )
    cfg = UzhiOCRConfig(
        enable_table_reread=True,
        enable_tts=False,
        enable_loop_retry=False,
        skip_blank_crops=False,
    )

    def _run_seq(responses: list[tuple[str, BlockLogprobStats, str]]) -> tuple[LayoutBlock, list[dict[str, Any]], dict[str, int]]:
        seq = list(responses)
        calls: list[dict[str, Any]] = []

        async def _fake_detailed(_http, _sem, img, _prompt, **kw):
            calls.append({"max_tokens": kw["max_tokens"], "size": img.size})
            return seq.pop(0)

        client = UzhiOCRClient(cfg)
        client._call_vlm_detailed_async = _fake_detailed  # type: ignore[method-assign]
        try:
            out_blk = asyncio.run(client._recognize_block_async(None, None, page, blk))  # type: ignore[arg-type]
            counters = client.get_metrics()["counters"]
        finally:
            client.close()
        return out_blk, calls, counters

    # Case 1: Good closed high-logprob table MUST NEVER be overwritten or re-read!
    out1, calls1, c1 = _run_seq([(good_html, BlockLogprobStats(-0.04, -0.09, 0.0, 24), "stop")])
    assert len(calls1) == 1
    assert "<td>Alpha</td>" in out1.content and "<td>Beta</td>" in out1.content
    assert c1.get("table_unclosed_8192_trig", 0) == 0
    assert c1.get("table_broken_pad24_clahe_trig", 0) == 0

    # Case 2: Unclosed HTML table (length-truncated) -> rescued at 8192 max_tokens!
    unclosed_html = "<table><tr><td>Item</td><td>Val</td></tr><tr><td>Alpha</td><td>10"
    out2, calls2, c2 = _run_seq(
        [
            (unclosed_html, BlockLogprobStats(-0.18, -0.40, 0.05, 18), "length"),
            (good_html, BlockLogprobStats(-0.05, -0.10, 0.0, 24), "stop"),
        ]
    )
    assert len(calls2) == 2
    assert calls2[1]["max_tokens"] == 8192
    assert c2["table_unclosed_8192_trig"] == 1
    assert c2["table_unclosed_8192_rescued"] == 1
    assert "<td>Beta</td>" in out2.content

    # Case 3: Empty / broken table -> rescued via 24px-padded polygon-quad + gated-CLAHE crop!
    out3, calls3, c3 = _run_seq(
        [
            ("No table detected", BlockLogprobStats(-0.40, -0.80, 0.2, 5), "stop"),
            (good_html, BlockLogprobStats(-0.06, -0.12, 0.0, 24), "stop"),
        ]
    )
    assert len(calls3) == 2
    assert c3["table_broken_pad24_clahe_trig"] == 1
    assert c3["table_broken_pad24_clahe_rescued"] == 1
    assert "<table>" in out3.content and "<td>Beta</td>" in out3.content

