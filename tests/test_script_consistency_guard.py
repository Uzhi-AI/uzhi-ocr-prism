"""Tests for Uzhi-OCR v3.1.0 cross-lingual script consistency & output hygiene guard."""

from __future__ import annotations

import pytest
from PIL import Image

from uzhi_ocr import (
    UzhiOCRClient,
    UzhiOCRConfig,
    count_script_chars,
    has_residual_markup,
    infer_page_dominant_non_cjk,
    needs_script_consistency_retry,
    strip_residual_markup,
)


def test_preserves_chinese_and_bilingual_pages_untouched() -> None:
    zh_blocks = [
        "优智科技 2026 年度财务报告",
        "本报告期内营业收入同比增长 18.6%，核心产品线保持稳健扩张。",
        "资产负债表及合并利润表附注说明。",
    ]
    assert infer_page_dominant_non_cjk(zh_blocks) is False
    for text in zh_blocks:
        assert needs_script_consistency_retry(text, "text", page_is_non_cjk=False) is None

    bilingual_blocks = [
        "Annual Financial Statement 2026 — 2026年度合并财务报表",
        "Total operating revenue reached USD 125.4M in fiscal year 2026 (营业总收入 1.254 亿美元).",
        "Independent Auditor's Report 独立审计师报告",
    ]
    assert infer_page_dominant_non_cjk(bilingual_blocks) is False


def test_detects_cross_script_anomaly_on_predominantly_latin_page() -> None:
    en_blocks = [
        (
            "The European Monetary System established exchange-rate bands across participating central banks "
            "and coordinated monetary stabilization policies throughout multiple business cycles."
        ),
        (
            "Empirical evidence from quarterly macroeconomic series confirms long-run convergence across regions, "
            "with lower volatility in nominal interest rates and cross-border trade settlements."
        ),
        "异常中文插入",
    ]
    assert infer_page_dominant_non_cjk(en_blocks) is True
    assert needs_script_consistency_retry(en_blocks[0], "text", page_is_non_cjk=True) is None
    assert needs_script_consistency_retry(en_blocks[2], "text", page_is_non_cjk=True) == "cross_script_anomaly"
    assert count_script_chars("<div>\\alpha + \\beta = 1</div>") == (0, 0)


def test_residual_markup_cleans_text_without_affecting_tables() -> None:
    assert has_residual_markup("Revenue <|box_start|> 120", "text") is True
    assert strip_residual_markup("Revenue <|box_start|> 120", "text") == "Revenue 120"
    assert has_residual_markup("<fcel>Col A<fcel>Col B<nl>", "text") is True
    assert has_residual_markup("<fcel>Col A<fcel>Col B<nl>", "table") is False
    assert needs_script_consistency_retry("<fcel>Col A<fcel>Col B<nl>", "table", page_is_non_cjk=True) is None


def test_client_script_guard_retries_anomalous_block_on_latin_page(tmp_path) -> None:
    img_path = tmp_path / "en_page.png"
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    # Distinct solid ink markers per horizontal band so thread-parallel Stage-2 crops are deterministic
    for y in range(20, 80):
        for x in range(20, 380, 4):
            img.putpixel((x, y), (10, 0, 0))
    for y in range(110, 180):
        for x in range(20, 380, 4):
            img.putpixel((x, y), (0, 10, 0))
    for y in range(210, 280):
        for x in range(20, 380, 4):
            img.putpixel((x, y), (0, 0, 10))
    img.save(img_path)

    def _mock_vlm(crop_img: Image.Image, prompt: str, _max_tokens: int) -> str:
        if "layout" in prompt.lower():
            return (
                "<box:10 10 950 300><label:text><up>\n"
                "<box:10 320 950 650><label:text><up>\n"
                "<box:10 680 950 950><label:text><up>"
            )
        if "original script and language" in prompt.lower():
            return "Section 3: Verified Appendix Note"
        r, g, b = crop_img.resize((1, 1)).getpixel((0, 0))
        if r >= g and r >= b:
            return (
                "This document summarizes quarterly operating metrics, revenue diversification, "
                "and capital allocation across global divisions for fiscal year reporting."
            )
        if g >= r and g >= b:
            return (
                "Detailed financial disclosures follow international accounting standards with "
                "independent audit schedules, cash flow reconciliations, and segment margins."
            )
        return "意外中文噪声"

    with UzhiOCRClient(UzhiOCRConfig(), call_vlm_override=_mock_vlm) as client:
        res = client.parse_file(img_path)
        assert "Section 3: Verified Appendix Note" in res["md_content"]
        assert "意外中文噪声" not in res["md_content"]
        metrics = client.get_metrics()
        assert metrics["enable_script_consistency_guard"] is True
        assert metrics["counters"]["script_guard_retries"] == 1
        assert metrics["counters"]["script_guard_cleaned"] == 1


def test_script_guard_env_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UZHI_OCR_ENABLE_SCRIPT_CONSISTENCY_GUARD", "false")
    cfg = UzhiOCRConfig()
    assert cfg.enable_script_consistency_guard is False


def test_hardened_two_pass_script_guard_loops_hangul_and_collapsed_pages() -> None:
    from uzhi_ocr import detect_degenerate_loop, evaluate_page_script_guard, is_unreadable_sentinel

    # 1. Punctuated & spaced single-CJK-char loops + [IMAGE] control token
    assert detect_degenerate_loop("[4] 恒. 壚. 壚. 壚. 壚. 壚. 壚. 壚. 壚. 壚. 壚. 壚. 壚.") == "degenerate_loop"
    assert detect_degenerate_loop("enter " + "金 " * 12) == "degenerate_loop"
    assert has_residual_markup("NULL [IMAGE] trailing", "text") is True
    assert is_unreadable_sentinel("[UNREADABLE]") is True
    assert is_unreadable_sentinel("Normal paragraph") is False

    # 2. Korean Hangul (syllables + compatibility Jamo) with CJK loop + 2 stray Hanzi
    ko_blocks = [
        "본 연구는 차세대 무선 네트워크 환경에서 실시간 센서 데이터를 안정적으로 수집하고 분석하는 분산 처리 아키텍처를 제안한다. ㄱㄴㄷㄹㅁㅂㅅㅇ",
        "[1] 豆鹤",
        "enter " + "金 " * 16,
        "측정 결과 지연 시간과 패킷 손실률이 기존 대비 크게 감소하였다.",
    ]
    suspects_ko, _ = evaluate_page_script_guard(ko_blocks)
    assert set(suspects_ko.keys()) == {1, 2}

    # 3. Collapsed Arabic/non-CJK page: massive condemned non-CJK loop + punctuated CJK loop + Katakana/Hanzi block
    collapsed = [
        "الهكمرتيقب يعنفل عج لس بوانكدا",
        "[4] 恒. 壚. 壚. 壚. 壚. 壚. 壚. 壚. 壚. 壚. 壚. 壚. 壚.",
        "<table><tr><td>" + "ال" * 200 + "</td></tr></table>",
        "NULL",
        "アムバ 豆 魔 奚 原 1358.24.09.16",
    ]
    suspects_col, _ = evaluate_page_script_guard(collapsed, ["text", "text", "table", "text", "text"])
    assert {1, 2, 4}.issubset(set(suspects_col.keys()))

    # 4. Pass-2 cross-block refinement catches 1-char Hanzi spliced into Arabic after condemning 2-char Hanzi block
    two_cjk = [
        "[1] 豆鹤",
        "الكمتيرقب يعهلنف عان لجس بوادىكارركمرك",
        "الهكمريتقب يعنل عف لجس بوانىداكمريتقراركة 蔯تكمري",
    ]
    suspects_two, _ = evaluate_page_script_guard(two_cjk)
    assert set(suspects_two.keys()) == {0, 2}


def test_hardened_guard_zero_false_positives_on_genuine_zh_ja_and_clean_tables() -> None:
    from uzhi_ocr import detect_degenerate_loop, evaluate_page_script_guard

    # Genuine Chinese with repeated digits/words and 6 single-char HTML table cells
    zh_blocks = [
        "2026年第一季度报告附注说明",
        "本期数值为 100,000,000.00，同比持平；合计 合计 500,000,000.00。",
        "<table><tr><td>项目</td><td>2025</td><td>2024</td><td>2023</td><td>2022</td><td>2021</td><td>2020</td></tr>"
        "<tr><td>指标</td><td>无</td><td>无</td><td>无</td><td>无</td><td>无</td><td>无</td></tr></table>",
    ]
    assert evaluate_page_script_guard(zh_blocks, ["title", "text", "table"])[0] == {}

    # Genuine Japanese (Kanji + Hiragana + Katakana + prolonged sound mark 'ー' + middle dot '・')
    ja_blocks = [
        "# 流体力学教育における一つの試み　―現象理解の重要性を求めて―",
        "被験物質投与液を 20 mL/kg の投与容量で投与するとき、最高投与用量は 2,000 mg/kg とする。",
        "データ・ファイル・システム・テスト・ケース・一覧（ーーーーーー）",
    ]
    assert evaluate_page_script_guard(ja_blocks)[0] == {}

    # Clean multi-column HTML table & LaTeX array spec must NOT false-positive
    clean_tbl = "<table><tr><td>Item</td>" + "".join("<td>Partly necessary</td>" for _ in range(7)) + "</tr></table>"
    assert detect_degenerate_loop(clean_tbl, "table") is None
    clean_latex = r"$$ A = \left[ \begin{array}{c c c c c c c c c c} 1 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \end{array} \right] $$"
    assert detect_degenerate_loop(clean_latex, "equation") is None


def test_bilingual_en_zh_math_exam_preserved_and_stray_dollar_sanitized():
    from uzhi_ocr.protocol import sanitize_latex
    from uzhi_ocr.script_guard import evaluate_page_script_guard

    # 1. Stray '$' / '$$' inside display formula stripped cleanly (escaped '\$' preserved)
    assert (
        sanitize_latex(r"\[ e_{2}=L\left((n+1)^{k/(k+1)}-n^{k/(k+1)}\right)$ \]")
        == r"e_{2}=L\left((n+1)^{k/(k+1)}-n^{k/(k+1)}\right)"
    )
    assert sanitize_latex(r"$ + \left(1-\epsilon\right) $$ x$") == r"+ \left(1-\epsilon\right)  x"
    assert sanitize_latex(r"\$100 + x") == r"\$100 + x"

    # 2. Chinese math textbook page with display equations + chapter header
    math_blocks = [
        "第二章 行列式",
        "$$\n=\\prod_{i=1}^{n}\\sin\\alpha_{i}\\cos\\alpha_{i} a_{1} x_{1} + a_{2} x_{2} + b_{1} y_{1} + c_{1} z_{1}\n$$",
        "$$\nD_{n+1} = \\det(A + x I + y J + z K + w L + u M + v N)\n$$",
        "2.0.56 (例2.15).",
    ]
    suspects_m, _ = evaluate_page_script_guard(math_blocks, ["title", "equation", "equation", "text"])
    assert suspects_m == {}

    # 3. English-heavy bilingual exam page with Chinese instructions & parenthetical gloss
    exam_blocks = [
        "This year, middle school students will study new textbooks published by Press (出版社) locally.",
        "Cooperation between schools is expanding rapidly across districts and regions.",
        "根据上述内容，判断下列句子正误，正确的在答题卡上将T涂黑。",
    ]
    suspects_e, _ = evaluate_page_script_guard(exam_blocks, ["text", "text", "text"])
    assert suspects_e == {}
