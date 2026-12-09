"""Unit tests for Uzhi-OCR protocol, OTSL converter, LaTeX sanitizer, and loop detector."""

from __future__ import annotations

from uzhi_ocr.client import UzhiOCRClient
from uzhi_ocr.config import UzhiOCRConfig
from uzhi_ocr.otsl import html_to_otsl, otsl_to_html, otsl_to_html_lenient, validate_otsl
from uzhi_ocr.protocol import (
    LayoutBlock,
    blocks_to_artifacts,
    format_block_content,
    has_degenerate_loop,
    parse_layout_output,
    sanitize_latex,
    should_accept_loop_retry,
)


def test_otsl_roundtrip_with_rowspan_and_colspan():
    html = '<table><tr><th colspan="2">Summary</th></tr><tr><td>A</td><td>100</td></tr></table>'
    otsl = html_to_otsl(html)
    ok, reason = validate_otsl(otsl)
    assert ok, reason
    rebuilt = otsl_to_html(otsl)
    assert 'colspan="2"' in rebuilt
    assert "Summary" in rebuilt and "100" in rebuilt


def test_otsl_lenient_caps_degenerate_columns():
    bad = "<fcel>Col1" + ("<ecel>" * 120) + "<nl><fcel>Val1<nl>"
    html = otsl_to_html_lenient(bad)
    assert html.startswith("<table>") and html.endswith("</table>")
    assert html.count("<td") <= 128


def test_parse_layout_and_list_aggregation():
    raw = (
        "<box:100 50 900 120><label:title><up>\n"
        "<box:100 150 900 400><label:list><up>\n"
        "<box:110 160 890 220><label:text><up>\n"
        "<box:110 240 890 320><label:text><up>\n"
    )
    blocks = parse_layout_output(raw)
    assert [b.block_type for b in blocks] == ["title", "list", "text", "text"]
    filled = [
        LayoutBlock(blocks[0].block_type, blocks[0].bbox_norm, 0, "Introduction"),
        blocks[1],
        LayoutBlock(blocks[2].block_type, blocks[2].bbox_norm, 0, "1. First item"),
        LayoutBlock(blocks[3].block_type, blocks[3].bbox_norm, 0, "2. Second item"),
    ]
    art = blocks_to_artifacts([((1000, 1000), filled)])
    assert "# Introduction" in art["md_content"]
    assert "1. First item  \n2. Second item" in art["md_content"]


def test_sanitize_latex_and_loop_detection():
    tex = sanitize_latex(r"$$ \left( a + b = 50% $$")
    assert r"\%" in tex
    assert r"\right." in tex
    assert has_degenerate_loop("<ecel>" * 70 + "x" * 200, "table")
    assert not has_degenerate_loop("".join(f"<fcel>Item{i}<fcel>{100 + i}<nl>" for i in range(12)), "table")
    assert has_degenerate_loop("<fcel>Item<fcel>100<nl>" * 12, "table")
    assert has_degenerate_loop(r"\quad" * 40 + "x" * 160, "equation")
    assert "<table>" in format_block_content("table", "<fcel>A<fcel>B<nl><fcel>1<fcel>2<nl>")


def test_v123_wide_sparse_tables_not_false_positived_and_anti_collapse_guard():
    # Regression 1: wide 18-row zero-matrix OTSL table (OmniDocBench page-dca64e05 pattern)
    row_hdr = "<fcel>Row" + "".join(f"<fcel>C{c}" for c in range(47)) + "<nl>"
    zero_rows = "".join(f"<fcel>R{r}" + ("<fcel>0" * 47) + "<nl>" for r in range(17))
    wide_zero_otsl = row_hdr + zero_rows
    assert validate_otsl(wide_zero_otsl)[0] is True
    assert not has_degenerate_loop(wide_zero_otsl, "table")

    # Regression 2: 28-row scientific table with repeated `ppb` unit row (page-b23ec9d4 pattern)
    ppb_row = "<fcel>Unit" + ("<fcel>ppb" * 15) + "<nl>"
    data_rows = "".join(f"<fcel>S{r}" + "".join(f"<fcel>{r}.{c}" for c in range(15)) + "<nl>" for r in range(27))
    ppb_otsl = ppb_row + data_rows
    assert validate_otsl(ppb_otsl)[0] is True
    assert not has_degenerate_loop(ppb_otsl, "table")

    # True degenerate loops MUST still be caught:
    # (a) Truncated / invalid OTSL with repeating cells
    truncated_loop = "<fcel>H1<fcel>H2<nl>" + ("<fcel>0" * 24)
    assert has_degenerate_loop(truncated_loop, "table")
    # (b) Trailing runaway empty cells
    assert has_degenerate_loop("<fcel>A<fcel>B<nl>" + ("<ecel>" * 30), "table")
    # (c) Phrase hallucination loop inside a cell (>=160 chars)
    assert has_degenerate_loop("<fcel>Header<nl><fcel>" + ("AlphaBeta" * 18) + "<nl>", "table")
    # (d) Extreme >=20 consecutive identical long rows
    dup_row = "<fcel>RepeatedLongCellContentA<fcel>RepeatedLongCellContentB<nl>"
    assert has_degenerate_loop(dup_row * 22, "table")

    # Anti-collapse guard: never let a collapsed 1-row 3-cell retry overwrite an 18-row table!
    collapsed_1r3c = "<fcel>1<fcel>2<fcel>3<nl>"
    assert should_accept_loop_retry(wide_zero_otsl, collapsed_1r3c, "table") is False
    # Valid recovery from a truncated loop to a clean multi-row table IS accepted
    clean_recovery = "<fcel>H1<fcel>H2<nl><fcel>10<fcel>20<nl><fcel>30<fcel>40<nl>"
    assert should_accept_loop_retry(truncated_loop, clean_recovery, "table") is True

    # Exact page-dca64e05 recovery regression: 1-row <lcel>*100 hard loop recovered into
    # an 18-row wide 0/1 matrix where 1 row has 1-cell width jitter (49 vs 50 cols)
    lcel_hard_loop = "<ecel><fcel>1" + ("<lcel>" * 22) + "<fcel>2" + ("<lcel>" * 120) + "<nl>"
    assert has_degenerate_loop(lcel_hard_loop, "table") is True
    jittered_18r = "".join(
        f"<fcel>Taxon_{r}" + ("<fcel>0" * (48 if r == 10 else 49)) + "<nl>"
        for r in range(18)
    )
    assert validate_otsl(jittered_18r)[0] is False  # row 10 has 49 cols vs 50
    assert has_degenerate_loop(jittered_18r, "table") is False
    assert should_accept_loop_retry(lcel_hard_loop, jittered_18r, "table") is True


def test_v123_latex_hline_korean_hallucination_and_vllm_payload_parity():
    from PIL import Image

    # 1. Illegal {\hline / {{\hline inside braces repaired before CDM pdflatex
    fixed_tex = sanitize_latex(r"\begin{array}{cc} a & b \\ {\hline c & d \\ {{\hline e & f \end{array}")
    assert r"{\hline" not in fixed_tex
    assert r"\hline" in fixed_tex

    # 2. Known 1.2B empty-box Korean hallucination filtered
    assert format_block_content("text", "연세대 의대 증원 관련 안내") == ""

    # 3. Payload parity with uzhi-ocr-serve: explicit system message + top_logprobs=1
    client = UzhiOCRClient(UzhiOCRConfig(vllm_url="http://127.0.0.1:9999/v1"))
    try:
        img = Image.new("RGB", (128, 64), (255, 255, 255))
        payload = client._build_payload(
            img,
            "\nThis is the image of a table. Please output the table in OTSL format.",
            max_tokens=6144,
            presence_penalty=1.0,
            frequency_penalty=0.005,
            repetition_penalty=1.0,
            request_logprobs=True,
        )
        assert payload["messages"][0] == {"role": "system", "content": "You are a helpful assistant."}
        assert payload["messages"][1]["role"] == "user"
        assert payload["logprobs"] is True
        assert payload["top_logprobs"] == 1
        assert payload["max_tokens"] == 6144
        assert payload["repetition_penalty"] == 1.0
    finally:
        client.close()


def test_v124_underline_retry_convergence_and_text_tts_opt_in(monkeypatch):
    stem = "4. 我知道小鱼儿在荷叶下玩得非常开心，是这句话告诉我的： "
    orig = stem + " ".join(["____"] * 94)
    retry = stem + " ".join(["____"] * 65)
    assert has_degenerate_loop(orig, "text") and has_degenerate_loop(retry, "text")
    # Converged (94 -> 65 runs, body preserved) -> accept
    assert should_accept_loop_retry(orig, retry, "text") is True
    # Barely shrank (94 -> 90) -> reject
    assert should_accept_loop_retry(orig, stem + " ".join(["____"] * 90), "text") is False
    # Body text dropped -> reject
    assert should_accept_loop_retry(orig, "4. " + " ".join(["____"] * 40), "text") is False
    # A different loop remaining in the body -> reject
    looped = stem + ("小鱼儿在荷叶下玩" * 30) + " ".join(["____"] * 40)
    assert should_accept_loop_retry(orig, looped, "text") is False
    # The underline convergence path is text-only (tables keep their own structural rules)
    from uzhi_ocr.protocol import _is_converged_underline_retry

    assert _is_converged_underline_retry(orig, retry, "table") is False

    for k in (
        "UZHI_OCR_ENABLE_TTS",
        "UZHI_OCR_TTS_FORMULA_ENABLED",
        "UZHI_OCR_TTS_TEXT_ENABLED",
        "UZHI_OCR_TTS_TABLE_ENABLED",
        "UZHI_OCR_TTS_LOGPROB_GATED",
        "UZHI_OCR_TTS_TEXT_LOGPROB_THRESH",
        "UZHI_OCR_TTS_TEXT_LOWCONF_RATIO",
    ):
        monkeypatch.delenv(k, raising=False)
    cfg = UzhiOCRConfig()
    # Production serving keeps single-pass fast default (enable_tts=False), while built-in
    # TTS preset parameters match the recommended high-accuracy evaluation configuration.
    assert cfg.enable_tts is False
    assert cfg.tts_formula_enabled is True
    assert cfg.tts_text_enabled is True
    assert cfg.tts_table_enabled is False
    assert cfg.tts_logprob_gated is True
    assert cfg.tts_text_logprob_thresh == -0.38
    assert cfg.tts_text_lowconf_ratio == 0.10


def test_validate_and_repair_mermaid_quarantine_and_zero_fp() -> None:
    from uzhi_ocr import parse_figure_specialist_output, validate_and_repair_mermaid

    # 1. Repairs unquoted parens/brackets/colons in node labels
    broken_labels = "flowchart TD\n    A[Encode (ViT-L/14)] --> B[Decode: Tokens [1..N]]\n    B --> C{Check: x > 0}"
    fixed, rep = validate_and_repair_mermaid(broken_labels)
    assert rep is True
    assert 'A["Encode (ViT-L/14)"]' in fixed
    assert 'B["Decode: Tokens [1..N]"]' in fixed
    assert 'C{"Check: x > 0"}' in fixed

    # 2. Repairs stray / unbalanced / nested markdown code fences
    unbalanced_fence = "```mermaid\nflowchart LR\n    X[Step (1)] --> Y[Done]"
    fixed_f, rep_f = validate_and_repair_mermaid(unbalanced_fence)
    assert rep_f is True
    assert "```" not in fixed_f
    assert fixed_f.startswith("flowchart LR\n")
    assert 'X["Step (1)"]' in fixed_f

    nested_fence = "```mermaid\n```mermaid\nflowchart TD\n    A --> B\n```\n```"
    fixed_n, rep_n = validate_and_repair_mermaid(nested_fence)
    assert rep_n is True
    assert fixed_n == "flowchart TD\n    A --> B"

    # 3. Prepends missing flowchart TD header on unmistakable unheaded Mermaid graph
    unheaded = "A[Input (raw)] --> B[Stage 1]\nB --> C[Output]"
    fixed_h, rep_h = validate_and_repair_mermaid(unheaded)
    assert rep_h is True
    assert fixed_h.startswith("flowchart TD\n")
    assert 'A["Input (raw)"]' in fixed_h

    # 4. ZERO false positives on valid Mermaid (raw, fenced, shapes, sequenceDiagram)
    valid_raw = 'flowchart TD\n    A["Input (x)"] --> B([Start])\n    B --> C[(Database)] --> D((End))'
    out_vr, rep_vr = validate_and_repair_mermaid(valid_raw)
    assert rep_vr is False and out_vr == valid_raw

    valid_fenced = f"```mermaid\n{valid_raw}\n```"
    out_vf, rep_vf = validate_and_repair_mermaid(valid_fenced)
    assert rep_vf is False and out_vf == valid_fenced

    valid_seq = "sequenceDiagram\n    Alice->>Bob: Request (HTTP/2): ok"
    out_seq, rep_seq = validate_and_repair_mermaid(valid_seq)
    assert rep_seq is False and out_seq == valid_seq

    # 5. ZERO false positives on non-diagram prose, math, and HTML tables
    for non_diag in (
        "The function f(x) = arr[0] maps key: value -> result.",
        "<table><tr><td>A[1] (x)</td><td>B:2</td></tr></table>",
        "$$f(x) = \\frac{1}{x} \\quad [0, 1]$$",
    ):
        out_nd, rep_nd = validate_and_repair_mermaid(non_diag)
        assert rep_nd is False and out_nd == non_diag

    # 6. Wired into format_block_content strictly for block_type == "diagram" & parse_figure_specialist_output
    diag_out = format_block_content("diagram", broken_labels)
    assert 'A["Encode (ViT-L/14)"]' in diag_out
    txt_out = format_block_content("text", broken_labels)
    assert 'A["Encode (ViT-L/14)"]' not in txt_out

    md_fig, meta_fig = parse_figure_specialist_output(unheaded, specialist="diagram")
    assert meta_fig is not None
    assert 'A["Input (raw)"]' in md_fig
    assert md_fig.startswith("```mermaid\nflowchart TD\n")


def test_parse_html_grids_and_compute_table_signature() -> None:
    from uzhi_ocr import compute_table_signature, parse_html_grids

    valid_html = (
        "<table>"
        "<tr><th rowspan='2'>Name</th><th colspan='2'>Metrics</th></tr>"
        "<tr><th>P</th><th>R</th></tr>"
        "<tr><td>Model A</td><td>97.5</td><td>98.1</td></tr>"
        "</table>"
    )
    grids = parse_html_grids(valid_html)
    assert len(grids) == 1
    assert grids[0]["rows"] == 3 and grids[0]["width"] == 3 and grids[0]["holes"] == 0
    sig = compute_table_signature(valid_html)
    assert sig is not None
    assert sig["valid"] is True
    assert sig["nonempty_rows"] == 3
    assert sig["num_tokens"] == ["97.5", "98.1"]

    broken_html = "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td></tr></table>"
    sig_bad = compute_table_signature(broken_html)
    assert sig_bad is not None
    assert sig_bad["valid"] is False
    assert sig_bad["holes"] == 1


def test_split_stacked_display_equations_and_zero_fp() -> None:
    from collections import Counter

    from PIL import Image, ImageDraw

    from uzhi_ocr import LayoutBlock, split_stacked_display_equations

    # 1. Case A: conjunction-separated array with 2 independent equations -> splits cleanly into 2 blocks
    img = Image.new("RGB", (600, 400), (255, 255, 255))
    arr_eq = (
        r"\begin{array}{rcl} "
        r"\int_{0}^{1} f(y) K(x, y) \, dy = g(x) &\\ "
        r"\text{and} &\\ "
        r"\int_{0}^{1} g(y) K(x, y) \, dy = f(x). "
        r"\end{array}"
    )
    m: Counter[str] = Counter()
    b_a = LayoutBlock("equation", (0.1, 0.2, 0.9, 0.5), 0, arr_eq)
    out_a = split_stacked_display_equations(img, b_a, metrics=m)
    assert len(out_a) == 2
    assert r"\int_{0}^{1} f(y) K(x, y)" in out_a[0].content
    assert r"\int_{0}^{1} g(y) K(x, y)" in out_a[1].content
    assert m["stacked_equations_conj_split"] == 1

    # 2. Case B: tall 3-band display crop with 3 stacked summed integrals -> splits cleanly into 3 blocks
    tall_img = Image.new("RGB", (600, 600), (255, 255, 255))
    draw = ImageDraw.Draw(tall_img)
    for y0 in (115, 195, 275):
        draw.rectangle([120, y0, 420, y0 + 38], fill=(20, 20, 20))
    sum_int = (
        r"\int_{-100}^{-10} \left(\frac{x^2-x}{x^3-3x+1}\right)^2 dx + "
        r"\int_{\frac{1}{101}}^{\frac{1}{11}} \left(\frac{x^2-x}{x^3-3x+1}\right)^2 dx + "
        r"\int_{\frac{101}{100}}^{\frac{11}{10}} \left(\frac{x^2-x}{x^3-3x+1}\right)^2 dx"
    )
    b_b = LayoutBlock("equation", (100 / 600.0, 100 / 600.0, 440 / 600.0, 340 / 600.0), 0, sum_int)
    out_b = split_stacked_display_equations(tall_img, b_b, metrics=m)
    assert len(out_b) == 3
    assert out_b[0].content.endswith("+")
    assert out_b[1].content.endswith("+")
    assert not out_b[2].content.endswith("+")
    assert m["stacked_integrals_split"] == 1

    # 3. ZERO FP negative tests: aligned derivation (a = b \\ = c), piecewise \left\{, and wide single-line sum
    deriv = r"\begin{aligned} f(x) &= x^2 + 2x + 1 \\ &= (x + 1)^2 \end{aligned}"
    assert len(split_stacked_display_equations(img, LayoutBlock("equation", (0.1, 0.2, 0.9, 0.4), 0, deriv))) == 1

    piecewise = r"\left\{\begin{array}{l} x + y = 1 \\ \text{and} \\ x - y = 0 \end{array}\right."
    assert len(split_stacked_display_equations(img, LayoutBlock("equation", (0.1, 0.2, 0.9, 0.5), 0, piecewise))) == 1

    wide_single_line = Image.new("RGB", (800, 300), (255, 255, 255))
    ImageDraw.Draw(wide_single_line).rectangle([40, 100, 760, 145], fill=(20, 20, 20))
    b_wide = LayoutBlock("equation", (40 / 800.0, 90 / 300.0, 760 / 800.0, 160 / 300.0), 0, sum_int)
    assert len(split_stacked_display_equations(wide_single_line, b_wide)) == 1

    # 4. 1x1 & multi-row borderless prose tables demoted cleanly to text; ruled tables stay table
    from uzhi_ocr import demote_unruled_single_col_prose_table

    plain_crop = Image.new("RGB", (600, 90), (255, 255, 255))
    b_1x1 = LayoutBlock(
        "table", (0.1, 0.4, 0.5, 0.45), 0, "<table><tr><td>(2) Find the 49th shape in this pattern.</td></tr></table>"
    )
    dem = demote_unruled_single_col_prose_table(plain_crop, b_1x1, metrics=m)
    assert dem.block_type == "text"
    assert "49th shape" in dem.content
    assert m["single_col_prose_table_demoted"] == 1

    ruled_crop = Image.new("RGB", (600, 90), (255, 255, 255))
    ImageDraw.Draw(ruled_crop).rectangle([10, 10, 590, 80], outline=(20, 20, 20), width=2)
    kept_ruled = demote_unruled_single_col_prose_table(ruled_crop, b_1x1)
    assert kept_ruled.block_type == "table"

    b_multi = LayoutBlock(
        "table",
        (0.1, 0.1, 0.9, 0.4),
        0,
        "<table><tr><td>This paragraph discusses the experimental method in full detail.</td></tr>"
        "<tr><td>The results confirm our earlier theoretical prediction cleanly.</td></tr></table>",
    )
    assert demote_unruled_single_col_prose_table(plain_crop, b_multi).block_type == "text"
    assert demote_unruled_single_col_prose_table(ruled_crop, b_multi).block_type == "table"
