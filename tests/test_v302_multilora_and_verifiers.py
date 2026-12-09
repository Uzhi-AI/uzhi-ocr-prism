"""Unit tests for Uzhi-OCR v3.0.2 Multi-LoRA channel routing, precision TeX hygiene,
Surgical Greedy High-Res Table Verifier (A3_px36m_ver2048), Tightened Text TTS v3.2b,
and Chart Specialist clean_heal/mbr5_det self-healing."""

from __future__ import annotations

import json

import httpx
from PIL import Image

from uzhi_ocr.client import UzhiOCRClient, _cap_max_pixels
from uzhi_ocr.config import UzhiOCRConfig
from uzhi_ocr.protocol import (
    BlockLogprobStats,
    accept_cjk_formula_candidate,
    accept_logprob_text_candidate,
    accept_surgical_table_candidate,
    needs_verifier_retry,
    repair_chart_json,
    sanitize_latex,
    select_chart_mbr_candidate,
    select_mbr_candidate,
    should_trigger_formula_tts,
    should_trigger_logprob_text_tts,
    should_trigger_surgical_table_tts,
)


def test_precision_tex_hygiene_and_zero_false_positive_division_blank() -> None:
    # Consecutive Unicode superscripts + Celsius/Fahrenheit + \dbinom
    assert sanitize_latex(r"x²³ + T = 25℃ + \dbinom{n}{k}") == r"x^{23} + T = 25^{\circ}\mathrm{C} + \binom{n}{k}"
    # Trailing leader-dot and quad equation tag stripping
    assert sanitize_latex(r"E = mc^2 \cdots\cdots (3.14)") == r"E = mc^2"
    assert sanitize_latex(r"a^2 + b^2 = c^2 \qquad {\mathrm{(A1.2a)}}") == r"a^2 + b^2 = c^2"
    # MUST NOT strip elementary Chinese division remainder blank (0/2352 regression guard!)
    div_blank = r"\square\div 8=\square\cdots\cdots(\qquad)"
    assert sanitize_latex(div_blank) == div_blank


def test_formula_verifier_left_right_env_stack_and_cjk_zoom() -> None:
    assert needs_verifier_retry(r"\left(a+b", "equation") == (True, "formula_unbalanced_left_right")
    assert needs_verifier_retry(r"\begin{aligned}\begin{cases}x\end{aligned}\end{cases}", "equation") == (
        True,
        "formula_unbalanced_env",
    )
    assert needs_verifier_retry(r"\left(\frac{a}{b}\right)", "equation") == (False, "")

    # CJK formula clean zoom trigger & acceptance gate
    trig, reason = should_trigger_formula_tts(r"\text{单价总金额} = a \times b", (400, 80), enable_cjk_zoom=True)
    assert trig and reason == "formula_cjk_clean_zoom"
    assert accept_cjk_formula_candidate(
        r"\text{单价总金额} = a \times b",
        BlockLogprobStats(mean_logprob=-0.30, low_conf_ratio=0.05, num_tokens=15),
        r"\text{单价总金额} = a \times b + c",
        BlockLogprobStats(mean_logprob=-0.22, low_conf_ratio=0.04, num_tokens=17),
    )
    # Hygiene penalty breaks MBR tie in favor of clean LaTeX
    chosen = select_mbr_candidate([r"a^2 + b^2 \qquad (1)", r"a^2 + b^2", r"a^2 + b^2"], "equation")
    assert chosen == r"a^2 + b^2"


def test_surgical_greedy_table_verifier_a3_px36m_ver2048() -> None:
    # 2D ViT pixel budget cap
    huge = Image.new("RGB", (3500, 2500), "white")
    capped = _cap_max_pixels(huge, 3_600_000)
    assert capped.width * capped.height <= 3_650_000
    assert capped.width < 3500 and capped.height < 2500

    # Mega-table gentle threshold triggers only on huge + uncertain tables
    good_tbl = "<fcel>A<fcel>B<nl><fcel>1<fcel>2<nl>"
    trig_mega, r_mega = should_trigger_surgical_table_tts(
        good_tbl,
        (2600, 1800),
        BlockLogprobStats(mean_logprob=-0.18, p10_logprob=-0.50, low_conf_ratio=0.03, num_tokens=50),
    )
    assert trig_mega and r_mega == "table_mega_low_lp"

    # Healthy normal-size table is NEVER touched
    trig_ok, _ = should_trigger_surgical_table_tts(
        good_tbl,
        (900, 500),
        BlockLogprobStats(mean_logprob=-0.10, p10_logprob=-0.20, low_conf_ratio=0.01, num_tokens=50),
    )
    assert not trig_ok

    # Accept strictly when grid>=0.95 and logprob improves >= 0.035 within [0.75, 1.35] len ratio
    assert accept_surgical_table_candidate(
        good_tbl,
        BlockLogprobStats(mean_logprob=-0.28, num_tokens=40),
        "<fcel>A<fcel>B<nl><fcel>10<fcel>20<nl>",
        BlockLogprobStats(mean_logprob=-0.21, num_tokens=40),
    )
    assert not accept_surgical_table_candidate(
        good_tbl,
        BlockLogprobStats(mean_logprob=-0.28, num_tokens=40),
        "<fcel>A<fcel>B<nl><fcel>10<fcel>20<nl>",
        BlockLogprobStats(mean_logprob=-0.26, num_tokens=40),  # +0.02 < 0.035
    )


def test_tightened_text_tts_v32b_gates() -> None:
    short_txt = "Short line"
    trig_short, _ = should_trigger_logprob_text_tts(
        short_txt,
        (200, 40),
        BlockLogprobStats(mean_logprob=-0.50, num_tokens=5),
        tightened_v32b=True,
    )
    assert not trig_short  # min_len=24 skips short fragments

    long_txt = "This is a realistic scanned paragraph with low confidence characters."
    trig_long, _ = should_trigger_logprob_text_tts(
        long_txt,
        (600, 80),
        BlockLogprobStats(mean_logprob=-0.42, low_conf_ratio=0.12, num_tokens=20),
        tightened_v32b=True,
    )
    assert trig_long
    assert not accept_logprob_text_candidate(
        long_txt,
        BlockLogprobStats(mean_logprob=-0.42, low_conf_ratio=0.12, num_tokens=20),
        long_txt + " extra",
        BlockLogprobStats(mean_logprob=-0.38, low_conf_ratio=0.12, num_tokens=21),  # +0.04 < 0.06
        tightened_v32b=True,
    )
    assert accept_logprob_text_candidate(
        long_txt,
        BlockLogprobStats(mean_logprob=-0.42, low_conf_ratio=0.12, num_tokens=20),
        long_txt.replace("characters", "character."),
        BlockLogprobStats(mean_logprob=-0.32, low_conf_ratio=0.10, num_tokens=20),  # +0.10 >= 0.06
        tightened_v32b=True,
    )


def test_chart_clean_heal_and_mbr5_det() -> None:
    # Truncated JSON is deterministically self-healed into strict valid JSON
    truncated = '{"chart_type": "bar", "title": "Revenue", "data_table_markdown": "| Year | Rev |\\n| --- | --- |\\n| 2023 | 120 |\\n| 2024 | 150 |\\n| 2025'
    healed = repair_chart_json(truncated)
    obj = json.loads(healed)
    assert obj["chart_type"] == "bar"
    assert "| 2024 | 150 |" in obj["data_table_markdown"]
    assert "| 2025" not in obj["data_table_markdown"]

    # Deterministic numeric-F1 MBR selects consensus candidate over outlier
    c_good1 = json.dumps({"chart_type": "bar", "data_table_markdown": "| Q | V |\n|---|---|\n| Q1 | 10 |\n| Q2 | 20 |"})
    c_good2 = json.dumps({"chart_type": "bar", "data_table_markdown": "| Q | V |\n|---|---|\n| Q1 | 10.0 |\n| Q2 | 20.1 |"})
    c_bad = json.dumps({"chart_type": "bar", "data_table_markdown": "| Q | V |\n|---|---|\n| Q1 | 999 |\n| Q2 | 888 |"})
    best = select_chart_mbr_candidate(
        [("base1280", c_bad, "stop"), ("hires1536", c_good1, "stop"), ("mid1024", c_good2, "stop")],
        orig_longest=900,
    )
    assert "10" in best and "999" not in best


def test_per_channel_multilora_routing_on_single_vllm_engine() -> None:
    seen_models: list[tuple[str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        user_msg = body["messages"][-1]["content"]
        prompt = next(part["text"] for part in user_msg if part.get("type") == "text")
        seen_models.append((request.url.host, model, prompt.strip()))
        if "Analyze the image layout" in prompt:
            out = (
                "<box:50 50 950 200><label:text><up>\n"
                "<box:50 220 950 420><label:equation><up>\n"
                "<box:50 450 950 750><label:table><up>\n"
            )
        elif "OTSL" in prompt:
            out = "<fcel>H1<fcel>H2<nl><fcel>1<fcel>2<nl>"
        elif "LaTeX" in prompt:
            out = r"a^2 + b^2 = c^2 \qquad (1)"
        else:
            out = "Hello Multi-LoRA World"
        return httpx.Response(200, json={"choices": [{"message": {"content": out}, "finish_reason": "stop"}]})

    cfg = UzhiOCRConfig(
        vllm_url="http://mock-vllm/v1",
        specialist_vllm_url="http://mock-specialist/v1",
        model_name="uzhi-ocr-prism-3.1",
        layout_lora_model="layout_s80",
        formula_lora_model="formula_s80",
        table_lora_model="table_s80",
        text_lora_model="text_s80",
        skip_blank_crops=False,
        enable_tts=False,
    )
    transport = httpx.MockTransport(handler)
    client = UzhiOCRClient(cfg)

    async def _run() -> dict:
        img = Image.new("RGB", (800, 1000), "white")
        async with httpx.AsyncClient(transport=transport) as http:
            sem = __import__("asyncio").Semaphore(4)
            _, blocks = await client.parse_page_async(img, http=http, sem=sem)
            return {"blocks": blocks}

    res = __import__("asyncio").run(_run())
    models_used = {m for _, m, _ in seen_models}
    hosts_used = {h for h, _, _ in seen_models}
    assert models_used == {"layout_s80", "formula_s80", "table_s80", "text_s80"}
    assert hosts_used == {"mock-vllm"}  # OCR Multi-LoRAs stay on the single base 1.2B vLLM pool!
    # Formula precision TeX hygiene automatically stripped trailing eqtag
    fm_blk = next(b for b in res["blocks"] if b.block_type == "equation")
    assert fm_blk.content == "a^2 + b^2 = c^2"
    snap = client.get_metrics()
    assert snap["formula_lora_model"] == "formula_s80"
    assert snap["table_lora_model"] == "table_s80"
    assert snap["text_lora_model"] == "text_s80"
    assert snap["layout_lora_model"] == "layout_s80"
    counters = snap["counters"]
    assert counters["lora_layout_routed"] == 1
    assert counters["lora_formula_routed"] == 1
    assert counters["lora_table_routed"] == 1
    assert counters["lora_text_routed"] == 1


def test_per_channel_dedicated_vllm_url_pools() -> None:
    seen_hosts: dict[str, set[str]] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        prompt = next(part["text"] for part in user_msg if part.get("type") == "text")
        if "Analyze the image layout" in prompt:
            ch = "layout"
            out = (
                "<box:50 50 950 200><label:text><up>\n"
                "<box:50 220 950 420><label:equation><up>\n"
                "<box:50 450 950 750><label:table><up>\n"
            )
        elif "OTSL" in prompt:
            ch = "table"
            out = "<fcel>A<fcel>B<nl><fcel>1<fcel>2<nl>"
        elif "LaTeX" in prompt:
            ch = "formula"
            out = "x^2"
        else:
            ch = "text"
            out = "hello"
        seen_hosts.setdefault(ch, set()).add(request.url.host)
        return httpx.Response(200, json={"choices": [{"message": {"content": out}, "finish_reason": "stop"}]})

    cfg = UzhiOCRConfig(
        vllm_url="http://base-npu/v1",
        formula_vllm_url="http://formula-npu/v1",
        table_vllm_url="http://table-npu/v1",
        text_vllm_url="http://text-npu/v1",
        skip_blank_crops=False,
        enable_tts=False,
    )
    client = UzhiOCRClient(cfg)

    async def _run() -> None:
        img = Image.new("RGB", (800, 1000), "white")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            await client.parse_page_async(img, http=http, sem=__import__("asyncio").Semaphore(4))

    __import__("asyncio").run(_run())
    assert seen_hosts == {
        "layout": {"base-npu"},
        "formula": {"formula-npu"},
        "table": {"table-npu"},
        "text": {"text-npu"},
    }
