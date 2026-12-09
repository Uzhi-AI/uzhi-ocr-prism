"""Tests for pure `uzhi_ocr` package exports, `UZHI_OCR_*` env config, OpenAPI, CLI, and model protocol invariants."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import uzhi_ocr
import uzhi_ocr.cli as uzhi_cli
import uzhi_ocr.client as uzhi_client
import uzhi_ocr.config as uzhi_config
import uzhi_ocr.otsl as uzhi_otsl
import uzhi_ocr.protocol as uzhi_protocol
import uzhi_ocr.serve as uzhi_serve
import uzhi_ocr.serve.app as uzhi_serve_app
import uzhi_ocr.table_semantics as uzhi_table_semantics
from uzhi_ocr import (
    LayoutBlock,
    UzhiOCRClient,
    UzhiOCRConfig,
    __version__,
    blocks_to_artifacts,
    extract_structured_tables,
    extract_structured_tables_from_content_list,
    parse_figure_specialist_output,
    parse_html_table_semantics,
    project_cell_bboxes,
)


def test_pure_uzhi_ocr_package_and_no_legacy_shims() -> None:
    assert uzhi_ocr.__version__ == __version__
    assert UzhiOCRClient is uzhi_client.UzhiOCRClient
    assert UzhiOCRConfig is uzhi_config.UzhiOCRConfig
    assert LayoutBlock is uzhi_protocol.LayoutBlock
    assert blocks_to_artifacts is uzhi_protocol.blocks_to_artifacts
    assert extract_structured_tables is uzhi_table_semantics.extract_structured_tables
    assert extract_structured_tables_from_content_list is uzhi_table_semantics.extract_structured_tables_from_content_list
    assert parse_figure_specialist_output is uzhi_protocol.parse_figure_specialist_output
    assert parse_html_table_semantics is uzhi_table_semantics.parse_html_table_semantics
    assert project_cell_bboxes is uzhi_table_semantics.project_cell_bboxes
    assert uzhi_serve.create_app is uzhi_serve_app.create_app

    # Pure uzhi_ocr package with no legacy alias shims or MetaPathFinder hooks
    assert not any(getattr(finder, "_is_uzhi_ocr_alias_finder", False) for finder in sys.meta_path)

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("uzhi_ocr.nonexistent_submodule_xyz")


def test_pure_uzhi_ocr_env_config_ignores_unknown_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    suffixes = ("VLLM_URL", "MODEL_NAME", "ENABLE_TTS", "PAGE_WORKERS", "TIMEOUT_SEC", "HOST", "PORT", "WORKERS")
    for prefix in ("UZHI_OCR_", "OTHER_OCR_", "ALT_OCR_"):
        for suffix in suffixes:
            monkeypatch.delenv(f"{prefix}{suffix}", raising=False)

    # 1. Unknown env prefixes are ignored
    monkeypatch.setenv("OTHER_OCR_VLLM_URL", "http://other-ocr:8001/v1")
    monkeypatch.setenv("ALT_OCR_VLLM_URL", "http://alt-ocr:8002/v1")
    monkeypatch.setenv("ALT_OCR_MODEL_NAME", "other-model")
    monkeypatch.setenv("ALT_OCR_ENABLE_TTS", "true")
    monkeypatch.setenv("ALT_OCR_PAGE_WORKERS", "4")
    monkeypatch.setenv("ALT_OCR_PORT", "8082")
    monkeypatch.setenv("OTHER_OCR_PORT", "8081")
    cfg_default = UzhiOCRConfig()
    assert cfg_default.vllm_url == "http://127.0.0.1:8095/v1"
    assert cfg_default.model_name == "uzhi-ocr-prism-3.2"
    assert cfg_default.enable_tts is False
    assert cfg_default.page_workers == 8
    assert uzhi_serve_app.build_serve_parser().parse_args([]).port == 18090
    assert uzhi_cli.build_parser().parse_args(["serve"]).port == 18090

    # 2. Canonical UZHI_OCR_* configures client and server cleanly (including custom vLLM served model names)
    monkeypatch.setenv("UZHI_OCR_VLLM_URL", "http://uzhi-primary:8003/v1")
    monkeypatch.setenv("UZHI_OCR_MODEL_NAME", "custom-vllm-served-model")
    monkeypatch.setenv("UZHI_OCR_ENABLE_TTS", "true")
    monkeypatch.setenv("UZHI_OCR_PAGE_WORKERS", "12")
    monkeypatch.setenv("UZHI_OCR_TIMEOUT_SEC", "450.0")
    monkeypatch.setenv("UZHI_OCR_PORT", "18091")
    monkeypatch.setenv("UZHI_OCR_HOST", "127.0.0.1")
    monkeypatch.setenv("UZHI_OCR_WORKERS", "2")
    cfg_uzhi = UzhiOCRConfig()
    assert cfg_uzhi.vllm_url == "http://uzhi-primary:8003/v1"
    assert cfg_uzhi.model_name == "custom-vllm-served-model"
    assert cfg_uzhi.enable_tts is True
    assert cfg_uzhi.page_workers == 12
    assert cfg_uzhi.timeout_sec == 450.0

    serve_args = uzhi_serve_app.build_serve_parser().parse_args([])
    assert serve_args.port == 18091
    assert serve_args.host == "127.0.0.1"
    assert serve_args.workers == 2

    cli_serve_args = uzhi_cli.build_parser().parse_args(["serve"])
    assert cli_serve_args.port == 18091
    assert cli_serve_args.host == "127.0.0.1"
    assert cli_serve_args.workers == 2


def test_openapi_healthz_brand_fields_and_models() -> None:
    client = UzhiOCRClient(UzhiOCRConfig(model_name="uzhi-ocr-prism-3.2"))
    app = uzhi_serve_app.create_app(client)

    with TestClient(app) as tc:
        schema = tc.get("/openapi.json").json()
        assert "Uzhi-OCR" in schema["info"]["title"]
        assert "KingdomAI" in schema["info"]["description"]

        for endpoint in ("/health", "/healthz", "/readyz"):
            resp = tc.get(endpoint)
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "ok"
            assert body["service"] == "uzhi-ocr"
            assert body["brand"] == "Uzhi-OCR"
            assert body["organization"] == "KingdomAI"
            assert body["version"] == __version__
            assert body["model"] == "uzhi-ocr-prism-3.2"
            assert "capabilities" in body

        models_resp = tc.get("/v1/models").json()["data"]
        assert [m["id"] for m in models_resp] == ["uzhi-ocr-prism-3.2"]
        assert all(m["owned_by"] == "uzhi-ai" for m in models_resp)


def test_cli_help_and_python_m_uzhi_ocr() -> None:
    cli_help = uzhi_cli.build_parser().format_help()
    assert "uzhi-ocr" in cli_help
    assert "Uzhi-OCR" in cli_help
    assert "KingdomAI" in cli_help

    serve_help = uzhi_serve_app.build_serve_parser().format_help()
    assert "uzhi-ocr-serve" in serve_help
    assert "Uzhi-OCR" in serve_help
    assert "KingdomAI" in serve_help

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "uzhi_ocr", "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=True,
    )
    assert "Uzhi-OCR" in proc.stdout
    assert "parse" in proc.stdout and "serve" in proc.stdout


def test_model_protocol_invariants_preserved() -> None:
    # Critical trained model prompt & token strings must remain untouched
    assert uzhi_protocol.NATIVE_PROMPTS["layout"] == "\nAnalyze the image layout."
    assert "OTSL" in uzhi_protocol.NATIVE_PROMPTS["table"]
    assert "LaTeX" in uzhi_protocol.NATIVE_PROMPTS["formula"]
    assert uzhi_protocol.LAYOUT_LINE_RE.match("<box:10 20 300 400><label:text><up>") is not None
    assert uzhi_otsl.validate_otsl("<ched>A<ched>B<nl><fcel>1<fcel>2<nl>")[0] is True


def test_version_sync_cli_flags_and_figure_specialist_opt_out(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{__version__}"' in pyproject_text

    # CLI --version & parse flags
    src_dir = str(repo_root / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "uzhi_ocr", "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=True,
    )
    assert __version__ in proc.stdout

    parse_default = uzhi_cli.build_parser().parse_args(["parse", "doc.pdf"])
    assert parse_default.dpi is None
    assert parse_default.enable_tts is None
    assert uzhi_cli.build_parser().parse_args(["parse", "doc.pdf", "--enable-tts"]).enable_tts is True
    assert uzhi_cli.build_parser().parse_args(["parse", "doc.pdf", "--no-tts"]).enable_tts is False

    # figure_specialists_active respects explicit False override even when LoRA names are configured
    monkeypatch.delenv("UZHI_OCR_ENABLE_FIGURE_SPECIALISTS", raising=False)
    assert UzhiOCRConfig(chart_lora_model="chart").figure_specialists_active is True
    assert UzhiOCRConfig(chart_lora_model="chart", enable_figure_specialists=False).figure_specialists_active is False
    monkeypatch.setenv("UZHI_OCR_ENABLE_FIGURE_SPECIALISTS", "false")
    monkeypatch.setenv("UZHI_OCR_CHART_LORA_MODEL", "chart")
    assert UzhiOCRConfig().figure_specialists_active is False

    # Sync context manager + repeated parse_file closes temporary event-loop AsyncClient cleanly
    from PIL import Image

    img_path = tmp_path / "tiny.png"
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    img.putpixel((32, 32), (0, 0, 0))
    img.save(img_path)

    def _mock_vlm(_img: Image.Image, prompt: str, _max_tokens: int) -> str:
        if "layout" in prompt.lower():
            return "<box:10 10 900 900><label:text><up>"
        return "Hello Uzhi-OCR"

    with UzhiOCRClient(UzhiOCRConfig(), call_vlm_override=_mock_vlm) as client:
        r1 = client.parse_file(img_path)
        assert "Hello Uzhi-OCR" in r1["md_content"]
        assert client._loop_state == {}
        r2 = client.parse_file(img_path)
        assert "Hello Uzhi-OCR" in r2["md_content"]
        assert client._loop_state == {}


def test_eval_script_defaults_to_tts_v31_and_port_8095(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("eval_omnidocbench", repo_root / "scripts" / "eval_omnidocbench.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for k in ("UZHI_OCR_VLLM_URL", "UZHI_OCR_MODEL_NAME", "UZHI_OCR_ENABLE_TTS"):
        monkeypatch.delenv(k, raising=False)

    # Default: port 8095 + TTS v3.1 high-accuracy preset ON without any extra env vars
    args = mod.build_parser().parse_args(["--images", "/tmp/imgs", "--output", "/tmp/out"])
    cfg = mod.resolve_eval_config(args)
    assert cfg.vllm_url == "http://127.0.0.1:8095/v1"
    assert cfg.model_name == "uzhi-ocr-prism-3.2"
    assert cfg.enable_tts is True
    assert cfg.tts_formula_enabled is True
    assert cfg.tts_text_enabled is True
    assert cfg.tts_table_enabled is False
    assert cfg.tts_text_logprob_thresh == -0.38
    assert cfg.tts_text_lowconf_ratio == 0.10

    # Honors UZHI_OCR_ENABLE_TTS=false when CLI flag omitted
    monkeypatch.setenv("UZHI_OCR_ENABLE_TTS", "false")
    assert mod.resolve_eval_config(mod.build_parser().parse_args(["--images", "/tmp/i", "--output", "/tmp/o"])).enable_tts is False
    # --enable-tts overrides env=false
    assert mod.resolve_eval_config(
        mod.build_parser().parse_args(["--images", "/tmp/i", "--output", "/tmp/o", "--enable-tts"])
    ).enable_tts is True
    # --no-tts overrides env=true
    monkeypatch.setenv("UZHI_OCR_ENABLE_TTS", "true")
    assert mod.resolve_eval_config(
        mod.build_parser().parse_args(["--images", "/tmp/i", "--output", "/tmp/o", "--no-tts"])
    ).enable_tts is False


def test_verify_deployment_defaults_auth_and_loop_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("verify_deployment", repo_root / "scripts" / "verify_deployment.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.delenv("UZHI_OCR_VLLM_URL", raising=False)
    monkeypatch.setenv("UZHI_OCR_SERVE_API_TOKEN", "verify-tok-123")
    args = mod.build_parser().parse_args([])
    assert args.vllm_url == "http://127.0.0.1:8095/v1"
    assert args.serve_url == "http://127.0.0.1:18090"
    assert args.api_token == "verify-tok-123"

    # Detects unclosed verbatim, verbatim+CJK+math hallucination, and incrementing variable loop
    assert mod.detect_repetition_loop(r"\begin{verbatim} E = mc^2") == "unclosed_verbatim_hallucination"
    assert (
        mod.detect_repetition_loop(r"\begin{verbatim} 公式：$F=ma$ 牛顿第二定律 \end{verbatim}")
        == "verbatim_math_prose_hallucination"
    )
    inc = "；".join(rf"$\ddot{{{ch}}}$ 是物体的加速度（以米每二次方秒）" for ch in "abcdefg")
    assert mod.detect_repetition_loop(inc) is not None

    # Legitimate ASCII verbatim snippet alongside separate Chinese prose + math MUST NOT false-positive
    legit = "如下代码演示循环：\n\\begin{verbatim}\nfor i in range(5):\n    print(i)\n\\end{verbatim}\n其中 $E = mc^2$。"
    assert mod.detect_repetition_loop(legit) is None

    # Respects UZHI_OCR_PORT, UZHI_OCR_MODEL_NAME, UZHI_OCR_API_KEY
    monkeypatch.setenv("UZHI_OCR_PORT", "18099")
    monkeypatch.setenv("UZHI_OCR_MODEL_NAME", "uzhi-ocr-prism-3.2-custom")
    monkeypatch.setenv("UZHI_OCR_API_KEY", "vllm-key-abc")
    args2 = mod.build_parser().parse_args([])
    assert args2.serve_url == "http://127.0.0.1:18099"
    assert args2.require_models == "uzhi-ocr-prism-3.2-custom"
    assert args2.vllm_api_key == "vllm-key-abc"


def test_nested_latex_otsl_ched_blank_env_and_eval_missing_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. Nested LaTeX environments pass verifier; crossed/unbalanced environments fail
    nested = r"\begin{aligned} A &= \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} \end{aligned}"
    assert uzhi_protocol.needs_verifier_retry(nested, "equation") == (False, "")
    crossed = r"\begin{aligned}\begin{pmatrix} 1 \end{aligned}\end{pmatrix}"
    assert uzhi_protocol.needs_verifier_retry(crossed, "equation") == (True, "formula_unbalanced_env")

    # 2. OTSL <ched> header cells count cleanly in otsl_grid_consistency
    otsl_ched = "<ched>Metric<ched>Score<nl><fcel>Overall<fcel>98.34<nl><fcel>Table<fcel>99.02<nl>"
    assert uzhi_protocol.otsl_grid_consistency(otsl_ched) == 1.0

    # 3. Empty/whitespace env vars fall back to defaults instead of crashing or flipping bools
    monkeypatch.setenv("UZHI_OCR_PAGE_WORKERS", "   ")
    monkeypatch.setenv("UZHI_OCR_TIMEOUT_SEC", "")
    monkeypatch.setenv("UZHI_OCR_ENABLE_LOOP_RETRY", "")
    monkeypatch.setenv("UZHI_OCR_ENABLE_FIGURE_SPECIALISTS", "")
    monkeypatch.setenv("UZHI_OCR_CHART_LORA_MODEL", "chart")
    cfg = UzhiOCRConfig()
    assert cfg.page_workers == 8
    assert cfg.timeout_sec == 300.0
    assert cfg.enable_loop_retry is True
    assert cfg.figure_specialists_active is True

    # 4. eval_omnidocbench isolates figure specialists, honors env stage2 cap, and fails fast on missing images
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("eval_omnidocbench_check", repo_root / "scripts" / "eval_omnidocbench.py")
    assert spec and spec.loader
    eval_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_mod)

    monkeypatch.setenv("UZHI_OCR_STAGE2_MAX_EDGE", "2560")
    eval_cfg = eval_mod.resolve_eval_config(eval_mod.build_parser().parse_args(["--images", "/tmp/i", "--output", "/tmp/o"]))
    assert eval_cfg.figure_specialists_active is False
    assert eval_cfg.stage2_max_edge == 2560

    gt = tmp_path / "gt.json"
    gt.write_text('[{"page_info": {"image_path": "missing_page.png"}}]', encoding="utf-8")
    imgs_dir = tmp_path / "imgs"
    imgs_dir.mkdir()
    rc = eval_mod.main(["--images", str(imgs_dir), "--gt-json", str(gt), "--output", str(tmp_path / "out")])
    assert rc == 2


def test_patch_teleocr_vllm_self_contained_and_rapidfuzz_declared(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert '"rapidfuzz>=3.0.0"' in pyproject_text

    # Fake site-packages vLLM layout: verify patch_teleocr_vllm patches both files idempotently without importing torch
    models_dir = tmp_path / "vllm" / "model_executor" / "models"
    models_dir.mkdir(parents=True)
    vl_py = models_dir / "qwen2_5_vl.py"
    q3_py = models_dir / "qwen3.py"
    vl_py.write_text('x = init_vllm_registered_model(architectures=["Qwen2ForCausalLM"])\n', encoding="utf-8")
    q3_py.write_text("class Qwen3ForCausalLM:\n    def __init__(self):\n        config = vllm_config.model_config.hf_config\n", encoding="utf-8")

    spec = importlib.util.spec_from_file_location("patch_teleocr_vllm", repo_root / "scripts" / "patch_teleocr_vllm.py")
    assert spec and spec.loader
    patch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patch_mod)

    monkeypatch.setattr(patch_mod.site, "getsitepackages", lambda: [str(tmp_path)])
    monkeypatch.setattr(patch_mod.site, "getusersitepackages", lambda: "")
    monkeypatch.setattr(patch_mod.sys, "path", [str(tmp_path)])

    assert patch_mod.main() == 0
    assert 'architectures=["Qwen3ForCausalLM"]' in vl_py.read_text(encoding="utf-8")
    assert "config = vllm_config.model_config.hf_config.get_text_config()" in q3_py.read_text(encoding="utf-8")
    # Second run is idempotent
    assert patch_mod.main() == 0
