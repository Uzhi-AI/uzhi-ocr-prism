"""Unit tests for Uzhi-OCR stateless FastAPI HTTP server (`/health`, `/v1/models`, `/v1/metrics`, `/parse`)."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image

from uzhi_ocr import __version__
from uzhi_ocr.client import UzhiOCRClient
from uzhi_ocr.config import UzhiOCRConfig
from uzhi_ocr.serve.app import create_app


def _make_png_bytes() -> bytes:
    img = Image.new("RGB", (200, 200), (240, 240, 240))
    for x in range(20, 180):
        img.putpixel((x, 20), (10, 10, 10))
        img.putpixel((x, 100), (10, 10, 10))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _mock_vlm(_img: Image.Image, prompt: str, _max_tokens: int) -> str:
    if "layout" in prompt.lower():
        return "<box:50 50 950 200><label:title><up>\n<box:50 250 950 800><label:table><up>"
    if "OTSL" in prompt:
        return "<ched>Metric<ched>Score<nl><fcel>Overall<fcel>98.34<nl>"
    return "Uzhi-OCR Benchmark Report"


def test_health_models_metrics_and_parse_endpoints():
    client = UzhiOCRClient(UzhiOCRConfig(), call_vlm_override=_mock_vlm)
    app = create_app(client)
    png = _make_png_bytes()

    with TestClient(app) as tc:
        # 1. Operational endpoints
        for probe in ("/health", "/healthz", "/readyz"):
            r = tc.get(probe)
            assert r.status_code == 200
            body = r.json()
            assert body["status"] == "ok"
            assert body["service"] == "uzhi-ocr"
            assert body["brand"] == "Uzhi-OCR"
            assert body["organization"] == "KingdomAI"
            assert body["version"] == __version__

        r_models = tc.get("/v1/models")
        assert r_models.status_code == 200
        model_ids = [m["id"] for m in r_models.json()["data"]]
        assert model_ids == ["uzhi-ocr-prism-3.2"]

        # 2. Primary canonical endpoint POST /parse (both `files` and single `file`)
        r_multi = tc.post("/parse", files=[("files", ("demo.png", png, "image/png"))])
        assert r_multi.status_code == 200
        j_multi = r_multi.json()
        assert j_multi["backend"] == "uzhi-ocr"
        assert j_multi["version"] == __version__
        md = j_multi["results"]["demo"]["md_content"]
        assert "# Uzhi-OCR Benchmark Report" in md
        assert "<table>" in md and "98.34" in md
        assert j_multi["results"]["demo"]["middle_json"]["_backend"] == "uzhi-ocr"

        r_single = tc.post("/parse", files={"file": ("single.png", png, "image/png")})
        assert r_single.status_code == 200
        assert "98.34" in r_single.json()["results"]["single"]["md_content"]

        # 3. Missing upload returns HTTP 400
        r_empty = tc.post("/parse")
        assert r_empty.status_code == 400

        # 4. Hidden MinerU-protocol endpoint POST /file_parse
        r_mineru = tc.post("/file_parse", files=[("files", ("mineru.png", png, "image/png"))])
        assert r_mineru.status_code == 200
        assert "98.34" in r_mineru.json()["results"]["mineru"]["md_content"]

        # 5. Metrics reflect completed parses
        r_metrics = tc.get("/v1/metrics")
        assert r_metrics.status_code == 200
        assert r_metrics.json()["counters"]["pages_total"] >= 3

        # 6. OpenAPI schema exposes only the slim canonical routes
        paths = set(tc.get("/openapi.json").json()["paths"].keys())
        assert paths == {"/health", "/v1/models", "/v1/metrics", "/parse"}


def test_legacy_async_task_and_tier_endpoints_removed():
    client = UzhiOCRClient(UzhiOCRConfig(), call_vlm_override=_mock_vlm)
    app = create_app(client)

    with TestClient(app) as tc:
        assert tc.post("/v1/tasks", json={"files": [{"file_name": "a.png"}]}).status_code == 404
        assert tc.get("/v1/tasks/job_123").status_code == 404
        assert tc.post("/v1/tasks/job_123/cancel").status_code == 404
        assert tc.put("/v1/uploads/job_123/0", content=b"x").status_code == 404
        assert tc.put("/v1/tasks/job_123/uploads/file-1", content=b"x").status_code == 404
        assert tc.get("/v1/results/job_123/0").status_code == 404
        assert tc.get("/v1/files/file-1/content").status_code == 404
        assert tc.get("/v1/tiers").status_code == 404
        assert tc.get("/v1/health").status_code == 404


def test_multi_vllm_url_and_specialist_url_parsing():
    cfg = UzhiOCRConfig(
        vllm_url="http://127.0.0.1:8096, http://127.0.0.1:8097/v1/",
        specialist_vllm_url="http://127.0.0.1:8095/v1",
        chart_lora_model="chart",
    )
    client = UzhiOCRClient(cfg, call_vlm_override=_mock_vlm)
    try:
        assert client._base_urls == ["http://127.0.0.1:8096/v1", "http://127.0.0.1:8097/v1"]
        assert client._specialist_urls == ["http://127.0.0.1:8095/v1"]
        metrics = client.get_metrics()
        assert metrics["vllm_endpoints"] == 2
        assert metrics["specialist_vllm_endpoints"] == 1
    finally:
        client.close()


def test_serve_inbound_auth_upload_limit_and_page_metric_dimensions():
    client = UzhiOCRClient(UzhiOCRConfig(), call_vlm_override=_mock_vlm)
    app = create_app(client, api_token="secret-uzhi-ocr-token", max_upload_bytes=2048)
    png = _make_png_bytes()

    with TestClient(app) as tc:
        # Health & models stay accessible for container probes
        assert tc.get("/health").status_code == 200
        assert tc.get("/v1/models").status_code == 200

        # Missing or wrong token rejected on /parse, /file_parse, /v1/metrics
        assert tc.get("/v1/metrics").status_code == 401
        assert tc.post("/parse", files={"file": ("a.png", png, "image/png")}).status_code == 401
        assert (
            tc.post(
                "/file_parse",
                files={"file": ("a.png", png, "image/png")},
                headers={"Authorization": "Bearer wrong-token"},
            ).status_code
            == 401
        )

        # Bearer and X-API-Key both succeed and emit width/height in page_metrics
        r_bearer = tc.post(
            "/parse",
            files={"file": ("ok.png", png, "image/png")},
            headers={"Authorization": "Bearer secret-uzhi-ocr-token"},
        )
        assert r_bearer.status_code == 200
        pm = r_bearer.json()["results"]["ok"]["page_metrics"]
        assert len(pm) == 1
        assert pm[0]["width"] == 200 and pm[0]["height"] == 200

        assert tc.get("/v1/metrics", headers={"X-API-Key": "secret-uzhi-ocr-token"}).status_code == 200

        # Oversized upload fails fast with HTTP 413
        oversized = b"x" * 3000
        r_413 = tc.post(
            "/parse",
            files={"file": ("big.bin", oversized, "application/octet-stream")},
            headers={"Authorization": "Bearer secret-uzhi-ocr-token"},
        )
        assert r_413.status_code == 413


def test_serve_empty_corrupt_and_duplicate_stem_uploads():
    client = UzhiOCRClient(UzhiOCRConfig(), call_vlm_override=_mock_vlm)
    app = create_app(client)
    png = _make_png_bytes()

    with TestClient(app) as tc:
        # Empty upload -> HTTP 400
        r_empty = tc.post("/parse", files={"file": ("empty.png", b"", "image/png")})
        assert r_empty.status_code == 400

        # Corrupt image upload -> HTTP 400
        r_bad_img = tc.post("/parse", files={"file": ("corrupt.png", b"not-an-image", "image/png")})
        assert r_bad_img.status_code == 400

        # Truncated PNG upload (raises OSError during Pillow decode) -> HTTP 400
        r_trunc_png = tc.post("/parse", files={"file": ("truncated.png", png[:48], "image/png")})
        assert r_trunc_png.status_code == 400

        # Corrupt PDF upload -> HTTP 400
        r_bad_pdf = tc.post("/parse", files={"file": ("corrupt.pdf", b"%PDF-1.4\nbroken", "application/pdf")})
        assert r_bad_pdf.status_code == 400

        # Duplicate filename stems in batch are disambiguated rather than overwriting
        r_dup = tc.post(
            "/parse",
            files=[
                ("files", ("report.png", png, "image/png")),
                ("files", ("report.jpg", png, "image/png")),
            ],
        )
        assert r_dup.status_code == 200
        keys = set(r_dup.json()["results"].keys())
        assert keys == {"report", "report_2"}


def test_serve_hides_disabled_lora_specialists():
    cfg = UzhiOCRConfig(chart_lora_model="chart", diagram_lora_model="diagram", enable_figure_specialists=False)
    client = UzhiOCRClient(cfg, call_vlm_override=_mock_vlm)
    app = create_app(client)

    with TestClient(app) as tc:
        health = tc.get("/health").json()
        assert health["capabilities"]["figure_specialists"] is False
        assert health["capabilities"]["chart_lora"] is None
        assert health["capabilities"]["diagram_lora"] is None

        models = [m["id"] for m in tc.get("/v1/models").json()["data"]]
        assert models == ["uzhi-ocr-prism-3.2"]

        metrics = tc.get("/v1/metrics").json()
        assert metrics["figure_specialists_active"] is False
        assert metrics["chart_lora_model"] is None
        assert metrics["diagram_lora_model"] is None
