"""Unit tests for deterministic, zero-dependency, span-aware cell-level BBox projection in Uzhi-OCR."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image

from uzhi_ocr import (
    LayoutBlock,
    UzhiOCRClient,
    UzhiOCRConfig,
    __version__,
    blocks_to_artifacts,
    extract_structured_tables,
    extract_structured_tables_from_content_list,
    parse_html_table_semantics,
    project_cell_bboxes,
)
from uzhi_ocr.serve.app import create_app


def _intersection_area(b1: list[float], b2: list[float]) -> float:
    ix0 = max(b1[0], b2[0])
    iy0 = max(b1[1], b2[1])
    ix1 = min(b1[2], b2[2])
    iy1 = min(b1[3], b2[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def test_version_is_current() -> None:
    assert __version__ == "3.2.3"


def test_project_cell_bboxes_exact_bounds_zero_overlap_and_span_union() -> None:
    table_bbox = [50.0, 120.0, 950.0, 620.0]
    html = (
        "<table>"
        "<tr><th rowspan='2'>项目名称</th><th colspan='2'>2025年度</th><th rowspan='2'>备注</th></tr>"
        "<tr><th>本期金额</th><th>占比(%)</th></tr>"
        "<tr><td>主营业务收入</td><td>12,345.67</td><td>85.2%</td><td>正常</td></tr>"
        "<tr><td rowspan='2'>合计分类</td><td>2,144.55</td><td>14.8%</td><td>补充说明\n第二行</td></tr>"
        "<tr><td>14,490.22</td><td>100.0%</td><td>总计</td></tr>"
        "</table>"
    )
    parsed = parse_html_table_semantics(html, table_bbox=table_bbox)
    assert parsed is not None
    assert parsed["num_rows"] == 5
    assert parsed["num_cols"] == 4
    cells = parsed["cells"]
    assert len(cells) == 16

    tx0, ty0, tx1, ty1 = table_bbox
    # 1. Exact bounds containment & bbox_source on every single cell
    for c in cells:
        bb = c.get("bbox")
        assert isinstance(bb, list) and len(bb) == 4
        assert c.get("bbox_source") == "projected_grid"
        cx0, cy0, cx1, cy1 = bb
        assert tx0 <= cx0 < cx1 <= tx1
        assert ty0 <= cy0 < cy1 <= ty1

    # 2. Zero interior overlap between every pair of distinct cells
    for i in range(len(cells)):
        for j in range(i + 1, len(cells)):
            assert _intersection_area(cells[i]["bbox"], cells[j]["bbox"]) == 0.0

    # 3. Merged cell bbox == exact union of constituent grid slots
    by_rc = {(c["row_idx"], c["col_idx"]): c for c in cells}

    # Colspan=2 header (0, 1) must equal horizontal union of (1, 1) and (1, 2)
    hdr_span = by_rc[(0, 1)]["bbox"]
    sub_left = by_rc[(1, 1)]["bbox"]
    sub_right = by_rc[(1, 2)]["bbox"]
    assert hdr_span[0] == sub_left[0]
    assert hdr_span[2] == sub_right[2]
    assert sub_left[2] == sub_right[0]
    assert hdr_span[3] == sub_left[1] == sub_right[1]

    # Rowspan=2 header (0, 0) must equal vertical union of row 0 and row 1
    row_hdr_span = by_rc[(0, 0)]["bbox"]
    assert row_hdr_span[1] == hdr_span[1] == ty0
    assert row_hdr_span[3] == sub_left[3] == sub_right[3]
    assert row_hdr_span[0] == by_rc[(2, 0)]["bbox"][0] == tx0
    assert row_hdr_span[2] == by_rc[(2, 0)]["bbox"][2]

    # Body rowspan=2 cell (3, 0) must equal vertical union of rows 3 and 4
    body_rspan = by_rc[(3, 0)]["bbox"]
    assert body_rspan[1] == by_rc[(3, 1)]["bbox"][1]
    assert body_rspan[3] == by_rc[(4, 1)]["bbox"][3] == ty1

    # Row 3 has a 2-line cell -> its height must be strictly greater than single-line row 4
    h_row3 = by_rc[(3, 1)]["bbox"][3] - by_rc[(3, 1)]["bbox"][1]
    h_row4 = by_rc[(4, 1)]["bbox"][3] - by_rc[(4, 1)]["bbox"][1]
    assert h_row3 > h_row4


def test_project_cell_bboxes_cjk_weighting_clamping_and_fractional_bounds() -> None:
    # Fractional bounds where naive round(tx0, 2) would drift outside [tx0, tx1]
    table_bbox = [10.004, 20.004, 510.996, 220.996]
    cells = [
        {"row_idx": 0, "col_idx": 0, "rowspan": 1, "colspan": 1, "text": ""},
        {"row_idx": 0, "col_idx": 1, "rowspan": 1, "colspan": 1, "text": "AB"},
        {"row_idx": 0, "col_idx": 2, "rowspan": 1, "colspan": 1, "text": "中文长文本项目说明内容"},
        {"row_idx": 1, "col_idx": 0, "rowspan": 1, "colspan": 1, "text": ""},
        {"row_idx": 1, "col_idx": 1, "rowspan": 1, "colspan": 1, "text": "12"},
        {"row_idx": 1, "col_idx": 2, "rowspan": 1, "colspan": 1, "text": "详细财务附注分析"},
    ]
    out = project_cell_bboxes(table_bbox, cells, num_rows=2, num_cols=3)
    assert out is cells
    tx0, ty0, tx1, ty1 = table_bbox
    for c in cells:
        cx0, cy0, cx1, cy1 = c["bbox"]
        assert tx0 <= cx0 < cx1 <= tx1
        assert ty0 <= cy0 < cy1 <= ty1

    w0 = cells[0]["bbox"][2] - cells[0]["bbox"][0]
    w1 = cells[1]["bbox"][2] - cells[1]["bbox"][0]
    w2 = cells[2]["bbox"][2] - cells[2]["bbox"][0]
    # CJK column is strictly widest; empty column still gets sensible width (>= 4% of table)
    assert w2 > w1 > 0
    assert w0 >= (tx1 - tx0) * 0.039
    assert abs((w0 + w1 + w2) - (tx1 - tx0)) < 1e-4


def test_project_cell_bboxes_preserves_existing_native_bbox_and_handles_degenerate() -> None:
    native_bb = [100.0, 200.0, 250.0, 260.0]
    cells = [
        {"row_idx": 0, "col_idx": 0, "row_span": 1, "col_span": 1, "text": "A", "bbox": list(native_bb), "bbox_source": "native"},
        {"row_idx": 0, "col_idx": 1, "row_span": 1, "col_span": 1, "text": "B"},
    ]
    project_cell_bboxes([100.0, 200.0, 500.0, 260.0], cells, num_rows=1, num_cols=2)
    assert cells[0]["bbox"] == native_bb
    assert cells[0]["bbox_source"] == "native"
    assert cells[1]["bbox"] is not None
    assert cells[1]["bbox_source"] == "projected_grid"

    # Degenerate/invalid bboxes must be no-op without raising
    for bad_bbox in [None, [], [1, 2, 3], [10, 10, 10, 50], [100, 10, 50, 50], [0, 0, float("nan"), 10], [True, 0, 10, 10]]:
        sample = [{"row_idx": 0, "col_idx": 0, "row_span": 1, "col_span": 1, "text": "X"}]
        res = project_cell_bboxes(bad_bbox, sample, num_rows=1, num_cols=1)  # type: ignore[arg-type]
        assert "bbox" not in res[0]

    # Zero rows/cols no-op
    sample2 = [{"row_idx": 0, "col_idx": 0, "text": "X"}]
    assert "bbox" not in project_cell_bboxes([0, 0, 100, 100], sample2, num_rows=0, num_cols=1)[0]


def test_end_to_end_extract_structured_tables_content_list_and_parse() -> None:
    md = (
        "<table>"
        "<tr><th>指标</th><th>数值</th></tr>"
        "<tr><td>营收</td><td>1,200.50</td></tr>"
        "</table>"
    )
    # 1. Direct extract_structured_tables with bbox
    st_list = extract_structured_tables(md, page_idx=0, bbox=[80, 200, 920, 480])
    assert len(st_list) == 1
    assert len(st_list[0]["cells"]) == 4
    assert all(
        c.get("bbox_source") == "projected_grid"
        and 80 <= c["bbox"][0] < c["bbox"][2] <= 920
        and 200 <= c["bbox"][1] < c["bbox"][3] <= 480
        for c in st_list[0]["cells"]
    )

    # 2. extract_structured_tables_from_content_list attaches cells onto content_list table item
    cl = [
        {"type": "table", "table_body": md, "bbox": [60, 150, 940, 500], "page_idx": 0},
    ]
    st_cl = extract_structured_tables_from_content_list(cl)
    assert len(st_cl) == 1
    assert "cells" in cl[0] and len(cl[0]["cells"]) == 4
    assert all(c["bbox_source"] == "projected_grid" for c in cl[0]["cells"])

    # 3. blocks_to_artifacts end-to-end
    blk = LayoutBlock(block_type="table", bbox_norm=(0.1, 0.2, 0.9, 0.7), angle=0, content=md)
    art = blocks_to_artifacts([((800, 1000), [blk])], include_table_semantics=True)
    assert len(art["tables_structured"]) == 1
    assert all("bbox" in c for c in art["tables_structured"][0]["cells"])
    table_cl_item = next(x for x in art["content_list"] if x["type"] == "table")
    assert "cells" in table_cl_item and len(table_cl_item["cells"]) == 4
    assert all(
        100 <= c["bbox"][0] < c["bbox"][2] <= 900 and 200 <= c["bbox"][1] < c["bbox"][3] <= 700
        for c in table_cl_item["cells"]
    )

    # 4. FastAPI /parse response carries cell bboxes in BOTH tables_structured and content_list
    def _mock_vlm(_img: Image.Image, prompt: str, _max_tokens: int) -> str:
        if "layout" in prompt.lower():
            return "<box:80 200 920 760><label:table><up>"
        if "OTSL" in prompt:
            return "<ched>科目<ched>金额<nl><fcel>货币资金<fcel>5,400.00<nl>"
        return ""

    client = UzhiOCRClient(UzhiOCRConfig(skip_blank_crops=False), call_vlm_override=_mock_vlm)
    app = create_app(client)
    buf = io.BytesIO()
    Image.new("RGB", (300, 300), (245, 245, 245)).save(buf, format="PNG")
    with TestClient(app) as tc:
        resp = tc.post("/parse", files=[("files", ("scan.png", buf.getvalue(), "image/png"))])
        assert resp.status_code == 200
        entry = resp.json()["results"]["scan"]
        assert len(entry["tables_structured"]) == 1
        ts_cells = entry["tables_structured"][0]["cells"]
        assert len(ts_cells) == 4
        assert all(c["bbox_source"] == "projected_grid" and len(c["bbox"]) == 4 for c in ts_cells)
        cl_table = next(x for x in entry["content_list"] if x["type"] == "table")
        assert "cells" in cl_table and len(cl_table["cells"]) == 4
        assert all(len(c["bbox"]) == 4 for c in cl_table["cells"])
