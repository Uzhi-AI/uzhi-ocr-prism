from __future__ import annotations

import asyncio

import httpx
from PIL import Image

from uzhi_ocr.client import UzhiOCRClient, _to_rgb_white_bg, _upscale_low_res_image
from uzhi_ocr.config import UzhiOCRConfig


def test_default_dpi_and_upscale_config_defaults(monkeypatch) -> None:
    monkeypatch.delenv("UZHI_OCR_DEFAULT_DPI", raising=False)
    monkeypatch.delenv("UZHI_OCR_MIN_IMAGE_LONG_EDGE", raising=False)
    monkeypatch.delenv("UZHI_OCR_MIN_IMAGE_MAX_SCALE", raising=False)
    cfg = UzhiOCRConfig()
    assert cfg.default_dpi == 220
    assert cfg.min_image_long_edge == 1680
    assert cfg.min_image_max_scale == 2.5
    assert cfg.min_image_short_edge == 96


def test_to_rgb_white_bg_composites_alpha_onto_white() -> None:
    rgba = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    rgba.putpixel((10, 10), (10, 20, 30, 255))
    rgb, owned = _to_rgb_white_bg(rgba)
    assert owned is True
    assert rgb.mode == "RGB"
    assert rgb.getpixel((0, 0)) == (255, 255, 255)
    assert rgb.getpixel((10, 10)) == (10, 20, 30)
    rgb.close()
    rgba.close()


def test_upscale_low_res_image_rules() -> None:
    # Low-res screenshot (679x398) -> upscaled cleanly to 1680x985 (<= 2.5x)
    small = Image.new("RGB", (679, 398), (255, 255, 255))
    up, did = _upscale_low_res_image(small, target_long_edge=1680, max_scale=2.5)
    assert did is True
    assert up.size == (1680, 985)
    up.close()
    small.close()

    # Very small screenshot (400x300) -> capped by max_scale=2.5 -> 1000x750
    tiny_shot = Image.new("RGB", (400, 300), (255, 255, 255))
    up2, did2 = _upscale_low_res_image(tiny_shot, target_long_edge=1680, max_scale=2.5)
    assert did2 is True
    assert up2.size == (1000, 750)
    up2.close()
    tiny_shot.close()

    # High-res page (>= 1680) -> untouched no-op
    hi = Image.new("RGB", (1800, 1200), (255, 255, 255))
    out_hi, did_hi = _upscale_low_res_image(hi, target_long_edge=1680)
    assert did_hi is False
    assert out_hi is hi
    hi.close()

    # Tiny icon (< 96 short edge) -> untouched no-op
    icon = Image.new("RGB", (64, 64), (255, 255, 255))
    out_icon, did_icon = _upscale_low_res_image(icon, target_long_edge=1680)
    assert did_icon is False
    assert out_icon is icon
    icon.close()

    # Disabled (target_long_edge=0) -> untouched no-op
    small2 = Image.new("RGB", (679, 398), (255, 255, 255))
    out_off, did_off = _upscale_low_res_image(small2, target_long_edge=0)
    assert did_off is False
    assert out_off is small2
    small2.close()


def test_parse_page_async_upscales_for_stage2_but_returns_original_size() -> None:
    seen_sizes: list[tuple[int, int]] = []

    def _fake_vlm(img: Image.Image, prompt: str, max_tokens: int) -> str:
        seen_sizes.append(img.size)
        if len(seen_sizes) == 1:
            return "<box:100 100 900 900><label:text><up>\n"
        return "测试内容"

    cfg = UzhiOCRConfig(min_image_long_edge=1680, min_image_max_scale=2.5, skip_blank_crops=False)
    client = UzhiOCRClient(cfg, call_vlm_override=_fake_vlm)
    img = Image.new("RGBA", (679, 398), (255, 255, 255, 255))

    async def _run() -> tuple[tuple[int, int], int]:
        async with httpx.AsyncClient() as http:
            sem = asyncio.Semaphore(4)
            size, blocks = await client.parse_page_async(img, http=http, sem=sem)
            return size, len(blocks)

    try:
        orig_size, n_blocks = asyncio.run(_run())
        assert orig_size == (679, 398)
        assert n_blocks == 1
        # Stage 1 is 1036x1036, Stage 2 crop is 80% of 1680x985 -> ~1344x788 (NOT 80% of 679x398!)
        assert seen_sizes[0] == (1036, 1036)
        assert seen_sizes[1][0] >= 1300
        assert seen_sizes[1][1] >= 750
        metrics = client.get_metrics()
        assert metrics["default_dpi"] == 220
        assert metrics["min_image_long_edge"] == 1680
        assert metrics["counters"]["low_res_upscaled_pages"] == 1
    finally:
        img.close()
        client.close()
