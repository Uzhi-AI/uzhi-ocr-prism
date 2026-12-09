"""Tests for structured table hierarchy/semantics, Multi-LoRA figure parsing, TTS v3.1,
and large/mixed-document stability hardening in open-source Uzhi-OCR."""

from __future__ import annotations

import asyncio
import io
import json

from fastapi.testclient import TestClient
from PIL import Image

from uzhi_ocr import (
    UzhiOCRClient,
    UzhiOCRConfig,
    extract_structured_tables,
    parse_figure_specialist_output,
)
from uzhi_ocr.client import _image_to_data_url
from uzhi_ocr.protocol import (
    BlockLogprobStats,
    accept_logprob_text_candidate,
    is_valid_mermaid_syntax,
    select_mbr_candidate,
    should_trigger_formula_tts,
    should_trigger_logprob_text_tts,
)
from uzhi_ocr.serve.app import create_app


def _make_sample_image(width: int = 320, height: int = 240, *, seed_offset: int = 0) -> Image.Image:
    img = Image.new("RGB", (width, height), (245, 245, 245))
    for x in range(20, width - 20):
        img.putpixel((x, 30 + (seed_offset % 10)), (15, 15, 15))
        img.putpixel((x, height // 2), (20, 20, 20))
    return img


def test_structured_table_multilevel_headers_and_14_semantic_types():
    md = (
        "单位：人民币万元\n\n"
        "<table>"
        "<tr><td rowspan='2'>项目</td><td colspan='2'>2025年度</td><td rowspan='2'>同比增速</td><td rowspan='2'>披露日期</td></tr>"
        "<tr><td>金额</td><td>占比</td></tr>"
        "<tr><td colspan='5'>一、营业收入明细</td></tr>"
        "<tr><td>  1. 主营业务收入</td><td>¥12,345.67</td><td>85.20%</td><td>+12.3%</td><td>2025-12-31</td></tr>"
        "<tr><td>    其中：海外收入</td><td>(1,200.00)</td><td>9.72%</td><td>-4.5%</td><td>2025-12-31</td></tr>"
        "<tr><td>营业收入合计</td><td>¥14,490.22</td><td>100.00%</td><td>+10.8%</td><td>2025-12-31</td></tr>"
        "</table>"
    )
    tables = extract_structured_tables(md)
    assert len(tables) == 1
    t = tables[0]
    assert t["num_rows"] == 6
    assert t["num_cols"] == 5
    assert t["header_row_indices"] == [0, 1]
    assert t["col_headers"][1]["path"] == ["2025年度", "金额"]
    assert t["col_headers"][2]["path"] == ["2025年度", "占比"]

    cells = {(c["row_idx"], c["col_idx"]): c for c in t["cells"]}
    assert cells[(0, 1)]["col_span"] == 2
    assert cells[(0, 0)]["row_span"] == 2
    assert cells[(3, 1)]["cell_type"] == "currency"
    assert abs(float(cells[(3, 1)]["parsed_value"]) - 12345.67) < 1e-3
    assert cells[(4, 1)]["parsed_value"] == -1200.0
    assert cells[(3, 2)]["cell_type"] == "percentage"
    assert cells[(3, 4)]["cell_type"] == "date"
    assert cells[(5, 0)]["cell_type"] == "total_label"

    rows_by_idx = {r["row_idx"]: r for r in t["rows"]}
    assert rows_by_idx[2]["is_section_header"] is True
    assert rows_by_idx[5]["is_total"] is True
    assert rows_by_idx[4]["indent_level"] >= rows_by_idx[3]["indent_level"]
    assert len(t["row_records"]) >= 3


def test_structured_table_kv_slash_pair_not_header_and_malformed_html_safe():
    kv_html = (
        "<table>"
        "<tr><td>总股本/流通股本</td><td>500/500</td></tr>"
        "<tr><td>市盈率(PE)</td><td>18.5x</td></tr>"
        "</table>"
    )
    tables = extract_structured_tables(kv_html)
    assert len(tables) == 1
    assert tables[0]["header_row_indices"] == []

    broken_html = "<table><tr><td colspan='999999' rowspan='999999'>A</td><td>123.45"
    broken_tables = extract_structured_tables(broken_html)
    assert len(broken_tables) == 1
    assert broken_tables[0]["num_cols"] <= 130


def test_tts_v31_triggers_mbr_and_logprob_gates():
    trig, reason = should_trigger_formula_tts(r"\begin{bmatrix} a & b \\ c & d \end{bmatrix}", (320, 64))
    assert trig is True and reason != ""

    lp_low = BlockLogprobStats(mean_logprob=-0.52, p10_logprob=-1.50, low_conf_ratio=0.14, num_tokens=30)
    lp_hi = BlockLogprobStats(mean_logprob=-0.12, p10_logprob=-0.30, low_conf_ratio=0.02, num_tokens=30)
    assert should_trigger_logprob_text_tts("Noisy scanned paragraph text.", (400, 60), lp_low)[0] is True
    assert should_trigger_logprob_text_tts("Clean confident paragraph text.", (400, 60), lp_hi)[0] is False
    assert accept_logprob_text_candidate("orig text here", lp_low, "clean text here", lp_hi) is True
    assert accept_logprob_text_candidate("orig text here", lp_low, "x", lp_hi) is False

    chosen = select_mbr_candidate(["x^2 + y^2 = z^2", "x^2 + y^2 = z^2", "x^2 + y^2 = w^2"], "equation")
    assert chosen == "x^2 + y^2 = z^2"


def test_multilora_figure_specialist_parsing_and_non_chart_suppression():
    chart_json = json.dumps(
        {
            "chart_type": "bar",
            "title": "Quarterly Revenue",
            "axes": {"x": "Quarter", "y": "USD M"},
            "data_table_markdown": "| Quarter | Revenue |\n| --- | ---: |\n| Q1 | 120 |\n| Q2 | 145 |",
            "summary": "Revenue grew from 120M in Q1 to 145M in Q2.",
        }
    )
    md, meta = parse_figure_specialist_output(chart_json, specialist="chart")
    assert "| Q1 | 120 |" in md
    assert meta is not None and meta["chart_type"] == "bar"

    diagram_json = json.dumps(
        {
            "chart_type": "diagram",
            "title": "Serving Architecture",
            "mermaid": "flowchart LR\n  A[PDF Input] --> B[Stage-1 Layout]\n  B --> C[Stage-2 Parallel OCR]",
            "summary": "Two-stage OCR pipeline.",
        }
    )
    md_d, meta_d = parse_figure_specialist_output(diagram_json, specialist="diagram")
    assert "```mermaid" in md_d and "A[PDF Input] --> B[Stage-1 Layout]" in md_d
    assert meta_d is not None and meta_d["mermaid_valid"] is True
    assert is_valid_mermaid_syntax(meta_d["mermaid"]) is True

    # Non-chart decorative photo must output ZERO Markdown (0 hallucinations)
    non_chart = json.dumps({"chart_type": "non_chart", "title": "", "mermaid": "", "summary": ""})
    md_nc, meta_nc = parse_figure_specialist_output(non_chart, specialist="chart")
    assert md_nc == ""
    assert meta_nc is not None and meta_nc["chart_type"] == "non_chart"


def test_page_fault_isolation_retry_and_fallback():
    seen_p1_widths: list[int] = []

    def _flaky_vlm(img: Image.Image, prompt: str, _max_tokens: int) -> str:
        # Stage-2 receives the actual cropped region whose width scales directly with page width:
        # - Page 0 (width 320): crop ~288 -> succeeds immediately
        # - Page 1 (width 600): first attempt crop > 400 -> raises transient error; downscale retry <= 280 -> succeeds!
        # - Page 2 (tinted green): always raises -> isolated non-crashing error block
        if "layout" in prompt.lower():
            r, g, b = img.getpixel((500, 500))
            if g > r + 40:
                raise RuntimeError("simulated unrecoverable page error")
            return "<box:50 50 950 400><label:text><up>"
        if img.size[0] > 400:
            seen_p1_widths.append(img.size[0])
            raise RuntimeError("transient OOM on oversized page crop")
        seen_p1_widths.append(img.size[0])
        return "Recovered page content"

    cfg = UzhiOCRConfig(
        page_workers=2,
        enable_page_fault_isolation=True,
        page_retry_max_edge=280,
        min_image_long_edge=0,
        skip_blank_crops=False,
    )
    client = UzhiOCRClient(cfg, call_vlm_override=_flaky_vlm)
    p0 = _make_sample_image(320, 240)
    p1 = _make_sample_image(600, 300)
    p2 = Image.new("RGB", (350, 240), (100, 220, 100))
    try:
        res = asyncio.run(client.parse_images_async([p0, p1, p2]))
    finally:
        client.close()

    assert len(res["page_metrics"]) == 3
    assert res["page_metrics"][0]["status"] == "ok" and res["page_metrics"][0]["retried"] is False
    assert res["page_metrics"][1]["status"] == "ok" and res["page_metrics"][1]["retried"] is True
    assert any(w > 400 for w in seen_p1_widths) and any(w <= 280 for w in seen_p1_widths)
    assert res["page_metrics"][2]["status"] == "error"
    assert "Recovered page content" in res["md_content"]
    assert "[Uzhi-OCR Page 3 Error:" in res["md_content"]


def _make_pdf_bytes(page_sizes_pt: list[tuple[int, int]]) -> bytes:
    """Build a valid multi-page PDF with exact point dimensions using Pillow only."""
    pages = [Image.new("RGB", (w, h), (250, 250, 250)) for w, h in page_sizes_pt]
    buf = io.BytesIO()
    try:
        pages[0].save(
            buf,
            format="PDF",
            resolution=72.0,
            save_all=True,
            append_images=pages[1:],
        )
        return buf.getvalue()
    finally:
        for p in pages:
            p.close()


def test_streaming_pdf_bounded_inflight_and_a0_cap():
    # Page 3 is an A0/CAD giant poster (3000 x 2400 pt -> would be >6000px without cap!)
    page_sizes = [(3000, 2400) if i == 3 else (595, 842) for i in range(6)]
    pdf_bytes = _make_pdf_bytes(page_sizes)

    # Also verify synchronous load_document_images works via pypdfium2 with A0 capping
    from uzhi_ocr.client import load_document_images

    sync_pages = load_document_images("mixed_a0.pdf", pdf_bytes, dpi=150, max_render_edge=1024)
    try:
        assert len(sync_pages) == 6
        assert max(sync_pages[3].size) <= 1024
        assert sync_pages[3].mode == "RGB"
    finally:
        for im in sync_pages:
            im.close()

    seen_sizes: list[tuple[int, int]] = []

    def _mock_vlm(img: Image.Image, prompt: str, _max_tokens: int) -> str:
        if "layout" in prompt.lower():
            return "<box:50 50 900 300><label:text><up>"
        seen_sizes.append(img.size)
        return "Parsed PDF block"

    cfg = UzhiOCRConfig(page_workers=2, max_inflight_pages=3, max_render_edge=1024, skip_blank_crops=False)
    client = UzhiOCRClient(cfg, call_vlm_override=_mock_vlm)
    try:
        res = asyncio.run(client.parse_bytes_async("mixed_a0.pdf", pdf_bytes, dpi=150))
    finally:
        client.close()

    assert len(res["middle_json"]["pdf_info"]) == 6
    a0_size = res["middle_json"]["pdf_info"][3]["page_size"]
    assert max(a0_size) <= 1024
    assert all(m["status"] == "ok" for m in res["page_metrics"])


def test_photo_adaptive_jpeg_modes():
    img = Image.new("RGB", (200, 200), (255, 255, 255))
    assert _image_to_data_url(img, fast_image_jpeg="off").startswith("data:image/png;base64,")
    assert _image_to_data_url(img, fast_image_jpeg="on").startswith("data:image/jpeg;base64,")
    assert _image_to_data_url(img, fast_image_jpeg="auto").startswith("data:image/png;base64,")


def test_serve_api_tables_structured_and_metrics():
    def _mock_vlm(_img: Image.Image, prompt: str, _max_tokens: int) -> str:
        if "layout" in prompt.lower():
            return "<box:50 50 950 200><label:title><up>\n<box:50 250 950 850><label:table><up>"
        if "OTSL" in prompt:
            return "<ched>Metric<ched>Score<nl><fcel>Overall<fcel>98.34%<nl><fcel>Total<fcel>$1,250.00<nl>"
        return "Financial Summary"

    cfg = UzhiOCRConfig(chart_lora_model="chart", diagram_lora_model="diagram", enable_figure_specialists=True)
    client = UzhiOCRClient(cfg, call_vlm_override=_mock_vlm)
    app = create_app(client)

    buf = io.BytesIO()
    _make_sample_image(300, 300).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    with TestClient(app) as tc:
        r_models = tc.get("/v1/models")
        model_ids = [m["id"] for m in r_models.json()["data"]]
        assert model_ids == ["uzhi-ocr-prism-3.2", "chart", "diagram"]

        r_parse = tc.post("/parse", files=[("files", ("fin.png", png_bytes, "image/png"))])
        assert r_parse.status_code == 200
        entry = r_parse.json()["results"]["fin"]
        assert "tables_structured" in entry and len(entry["tables_structured"]) == 1
        st = entry["tables_structured"][0]
        assert st["num_rows"] == 3 and st["num_cols"] == 2
        cells = {(c["row_idx"], c["col_idx"]): c for c in st["cells"]}
        assert cells[(1, 1)]["cell_type"] == "percentage"
        assert cells[(2, 1)]["cell_type"] == "currency"

        r_metrics = tc.get("/v1/metrics")
        assert r_metrics.status_code == 200
        assert r_metrics.json()["counters"]["structured_tables_extracted"] >= 1
