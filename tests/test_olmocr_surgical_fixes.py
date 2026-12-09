"""Unit tests for surgical olmOCR/math/layout fixes (#1-#6) in uzhi_ocr (clean-room Prism)."""

from __future__ import annotations

import asyncio

from PIL import Image

from uzhi_ocr.client import UzhiOCRClient
from uzhi_ocr.config import UzhiOCRConfig
from uzhi_ocr.protocol import (
    LayoutBlock,
    blocks_to_artifacts,
    crop_block_image,
    normalize_inline_math,
    repair_invalid_latex_syntax,
    sanitize_latex,
)


def test_fix1_strictly_invalid_latex_repairs_and_preserves_trailing_punct() -> None:
    s1 = sanitize_latex(r"$$M(3,2d+1) = 3 \cdot 2^{d} - 2, \eqno(10)$$")
    assert r"\eqno" not in s1
    assert s1.endswith(",")

    assert repair_invalid_latex_syntax(r"T = \llbracket U \rrbrack") == r"T = \llbracket U \rrbracket"
    assert repair_invalid_latex_syntax(r"T = \llbrack U \rrbracket") == r"T = \llbracket U \rrbracket"
    assert repair_invalid_latex_syntax(r"\theta(s \otimes t) = [\![s \otimes t] \]") == r"\theta(s \otimes t) = \llbracket s \otimes t \rrbracket"
    assert repair_invalid_latex_syntax(r"\minimize \frac{1}{2} x^T P x") == r"\operatorname{minimize} \frac{1}{2} x^T P x"
    assert repair_invalid_latex_syntax(r"\mathbf{H}_{r}^{\mathrm{NLoS}}_{m_r, n}") == r"{\mathbf{H}_{r}^{\mathrm{NLoS}}}_{m_r, n}"
    assert normalize_inline_math(r"We have $\lim \inf_{i\to\infty} d(i) \geq R$.") == r"We have $\liminf_{i\to\infty} d(i) \geq R$ ."
    assert repair_invalid_latex_syntax(r"x_t = \arg(z_t) + 2\pi m,\ ") == r"x_t = \arg(z_t) + 2\pi m,"
    assert repair_invalid_latex_syntax(r"a = 1 \\").endswith(r"\\")
    assert repair_invalid_latex_syntax(r"\int_{\sqrt{1+2x-x^{2}}}^{dx}=\int_{\sqrt{2-(1-x)^{2}}}^{dx}") == (
        r"\int \frac{dx}{\sqrt{1+2x-x^{2}}}=\int \frac{dx}{\sqrt{2-(1-x)^{2}}}"
    )
    assert repair_invalid_latex_syntax(r"-\frac{1}{a^2}\int_{\frac{dx}{(a^2+x^2)^{n-1}}}") == (
        r"-\frac{1}{a^2}\int \frac{dx}{(a^2+x^2)^{n-1}}"
    )
    assert sanitize_latex(r"$$u = \frac{x}{n+1}.$$") == r"u = \frac{x}{n+1}."


def test_fix2_merge_fragmented_numbered_equation_lines_and_prose_guard() -> None:
    line1 = r"224. (2 $x y - y^{2} + 6 x^{2}$) $d x + (3 y^{2} + x^{2} - 2 x y) d y = 0$."
    assert normalize_inline_math(line1) == r"224. $(2 x y - y^{2} + 6 x^{2}) d x + (3 y^{2} + x^{2} - 2 x y) d y = 0$ ."

    line2 = r"228. (1 + $x^{2}$) dy + (xy + x) dx = 0."
    assert normalize_inline_math(line2) == r"228. $(1 + x^{2}) dy + (xy + x) dx = 0$ ."

    prose = r"218. Volume bounded by the cylinder $x^2 + y^2 = 2ax$ and the cone $z^2 = x^2 + y^2$."
    assert normalize_inline_math(prose).startswith("218. Volume bounded by the cylinder $x^2 + y^2 = 2ax$")


def test_fix3_equation_stage2_crop_padding_clamped_and_safe() -> None:
    img = Image.new("RGB", (1000, 1000), (255, 255, 255))
    client = UzhiOCRClient(UzhiOCRConfig(crop_padding=0.0))
    try:
        eq_blk = LayoutBlock("equation", (0.20, 0.30, 0.70, 0.36), 0, "")
        eq_crop = client._crop_block_for_stage2(img, eq_blk, padding=0.0)
        assert eq_crop.size == (520, 72)
        eq_crop.close()

        txt_blk = LayoutBlock("text", (0.20, 0.30, 0.70, 0.36), 0, "")
        txt_crop = client._crop_block_for_stage2(img, txt_blk, padding=0.0)
        assert txt_crop.size == (500, 60)
        txt_crop.close()

        direct = crop_block_image(img, eq_blk, pad_x_px=8, pad_y_px=6)
        assert direct.size == (516, 72)
        direct.close()
    finally:
        client.close()


def test_fix4_cross_block_dehyphenation_body_text_only() -> None:
    blocks = [
        LayoutBlock("text", (0.1, 0.1, 0.5, 0.2), 0, "Cette loi dans le Jura, départe-"),
        LayoutBlock("text", (0.1, 0.2, 0.5, 0.3), 0, "ment rural et montagnard."),
    ]
    art = blocks_to_artifacts([((1000, 1000), blocks)], include_table_semantics=False)
    assert art["md_content"].strip() == "Cette loi dans le Jura, département rural et montagnard."

    guarded = [
        LayoutBlock("title", (0.1, 0.1, 0.5, 0.15), 0, "Section Multi-"),
        LayoutBlock("text", (0.1, 0.16, 0.5, 0.25), 0, "column overview."),
        LayoutBlock("text", (0.1, 0.26, 0.5, 0.35), 0, "This is well-"),
        LayoutBlock("text", (0.1, 0.36, 0.5, 0.45), 0, "Known proper noun."),
    ]
    art_g = blocks_to_artifacts([((1000, 1000), guarded)], include_table_semantics=False)
    assert "# Section Multi-\n\ncolumn overview." in art_g["md_content"]
    assert "well-\n\nKnown proper noun." in art_g["md_content"]


def test_fix6_multiblock_latin_loop_salvage() -> None:
    loop_tail = " and then the red cross " * 25
    clean_prefix = "Event of a Battle that can help what then measures me feel grow to in a single day."

    def _mock_vlm(_img: Image.Image, _prompt: str, _max_tok: int) -> str:
        return clean_prefix + loop_tail

    client = UzhiOCRClient(UzhiOCRConfig(enable_tts=False), call_vlm_override=_mock_vlm)
    try:
        rgb = Image.new("RGB", (800, 1000), (255, 255, 255))
        blocks = [
            LayoutBlock("text", (0.05, 0.05, 0.45, 0.25), 0, clean_prefix + loop_tail),
            LayoutBlock("text", (0.05, 0.30, 0.45, 0.50), 0, "Normal clean English paragraph anchor."),
        ]
        out = asyncio.run(
            client._apply_script_consistency_guard_async(
                http=None,  # type: ignore[arg-type]
                sem=asyncio.Semaphore(4),
                page_image=rgb,
                blocks=blocks,
            )
        )
        assert "Event of a Battle" in out[0].content
        assert out[1].content.startswith("Normal clean English")
    finally:
        client.close()


def test_wave2_table_demotion_key_desc_guard() -> None:
    from uzhi_ocr.protocol import demote_unruled_single_col_prose_table

    long_desc = (
        "Turning on the Accessibility mode enables the accessibility features if you use only the keyboard. "
        "When Accessibility Mode is enabled, the tables display options to enable multi-row selection. "
        "The assistive technology provides access to menus. Skip to content is enabled on every page."
    )
    opt_tbl = (
        "<table>"
        "<tr><td>Option</td><td>Description</td></tr>"
        f"<tr><td>Accessibility Mode</td><td>{long_desc}</td></tr>"
        "<tr><td>Email Addresses</td><td>Configure recipient email notifications for reports.</td></tr>"
        "</table>"
    )
    borderless = Image.new("RGB", (600, 300), (255, 255, 255))
    kept = demote_unruled_single_col_prose_table(
        borderless, LayoutBlock("table", (0.05, 0.05, 0.95, 0.90), 0, opt_tbl)
    )
    assert kept.block_type == "table" and kept.content == opt_tbl


def test_wave2_numbered_algebra_comma_eqs_and_katex_crashes() -> None:
    assert normalize_inline_math(r"18. 12 $a - \{(a+b) - [b - (a-b)] - a\}$.") == (
        r"18. $12 a - \{(a+b) - [b - (a-b)] - a\}$ ."
    )
    assert normalize_inline_math("13. a + b - [(b + d) - (a - b)].") == (
        "13. $a + b - [(b + d) - (a - b)]$ ."
    )
    assert normalize_inline_math("50 $(11 - x) + 10x = 310$.").count("$") == 2

    assert normalize_inline_math(r"If $x^2 + x\sqrt{2} + 1 = 0$, $x = \frac{\sqrt{-1}-1}{\sqrt{2}}$") == (
        r"If $x^2 + x\sqrt{2} + 1 = 0, x = \frac{\sqrt{-1}-1}{\sqrt{2}}$"
    )
    assert normalize_inline_math(r"Since $\frac{\pi}{4} = 45^{\circ}$, cos $\frac{3\pi}{4} = -\sin\frac{\pi}{4}$.") == (
        r"Since $\frac{\pi}{4} = 45^{\circ}, \cos \frac{3\pi}{4} = -\sin\frac{\pi}{4}$ ."
    )

    assert repair_invalid_latex_syntax(r"\int\displaylimits_{t}^{\infty} q(s) ds") == r"\int\limits_{t}^{\infty} q(s) ds"
    assert repair_invalid_latex_syntax(r"{\sup}\limits_{t \geq 0} |x(t)|") == r"\sup\limits_{t \geq 0} |x(t)|"
    assert repair_invalid_latex_syntax(r"\mathop{\sup}\limits_{t \in \mathbb{R}} f(t)") == r"\mathop{\sup}\limits_{t \in \mathbb{R}} f(t)"
    assert repair_invalid_latex_syntax(r"x \in \mathbb{T} \), y = 1") == r"x \in \mathbb{T} , y = 1"
