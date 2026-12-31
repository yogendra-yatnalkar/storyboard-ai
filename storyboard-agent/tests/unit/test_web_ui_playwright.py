"""
Offline Headless Chrome Playwright End-to-End Test for Storyboard AI Studio RV4 Web UI.

Boots the real FastAPI app on an ephemeral localhost port, drives it via system Chrome
through Playwright (100% offline, $0.00 API spend, external non-localhost URLs intercepted),
verifies:
1. Initial RV4 creator controls defaults & layout (`web_ui_creator.png`).
2. Real drag-and-drop / multi-file upload via `set_input_files`, chip rendering, sizes, & remove.
3. RV4 control toggles (Motion Strategy, Hero/Action Resolution, Grid Layout, Lyria BGM, Max Budget).
4. Switching to Local Folder (Localhost) tab & live `POST /api/assets/scan-folder` preview
   (`web_ui_upload_and_controls.png`).
5. Opening the itemized Cost Breakdown drawer and Translate Video tab.
6. Strictly ZERO browser console errors and ZERO uncaught page errors.
"""
import json
import socket
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import pytest
import uvicorn

THIS_FILE = Path(__file__).resolve()
AGENT_ROOT = THIS_FILE.parents[2]
PROJECT_ROOT = THIS_FILE.parents[3]

for path_str in (str(AGENT_ROOT), str(PROJECT_ROOT)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

# pylint: disable=wrong-import-position
from tools.canvas_animator import detect_browser_executable
from web import server as web_server
from web.runner_service import service
# pylint: enable=wrong-import-position

QA_SCREENSHOT_DIR = PROJECT_ROOT / "spikes" / "outputs" / "rv4_ui_qa"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_port(port: int, timeout_sec: float = 10.0) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.25)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise TimeoutError(f"FastAPI test server did not open 127.0.0.1:{port} within {timeout_sec}s.")


def _seed_sample_history_run(output_dir: Path) -> str:
    folder_name = "2026-12-27-currency-exchange-demo-qa01"
    run_dir = output_dir / folder_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(
        json.dumps({"run_id": "run_qa_demo", "title": "Currency Exchange Demo", "language": "english"}),
        encoding="utf-8",
    )
    (run_dir / "cost_report.json").write_text(
        json.dumps({
            "run_id": "run_qa_demo",
            "total_cost_usd": 0.4125,
            "video_duration_seconds": 150.0,
            "usd_per_minute": 0.165,
            "by_modality": {"llm": {"cost_usd": 0.18, "prompt_tokens": 25000, "output_tokens": 9000}},
            "by_agent": {"StoryArchitect": {"cost_usd": 0.10}, "SceneProducer": {"cost_usd": 0.3125}},
            "by_scene": {"part_1": {"cost_usd": 0.4125}},
        }),
        encoding="utf-8",
    )
    (run_dir / "transcript.json").write_text(
        json.dumps({"language": "english", "segments": [{"start": 0.0, "end": 3.0, "text": "FX Demo."}]}),
        encoding="utf-8",
    )
    (run_dir / "master_clean.mp4").write_bytes(b"ftypmp42_clean")
    (run_dir / "master_subtitled_english.mp4").write_bytes(b"ftypmp42_subtitled")
    return folder_name


def test_web_ui_rv4_playwright_e2e_and_visual_qa(tmp_path, monkeypatch):
    """Drives the real FastAPI Web UI in headless Chrome offline with 0 console/page errors."""
    playwright_sync = pytest.importorskip("playwright.sync_api")
    chrome_exe = detect_browser_executable()
    if not chrome_exe:
        pytest.skip("No local Chrome/Chromium executable detected.")

    # Isolated temporary output dir + local folder + sample SFX manifest
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    seeded_folder = _seed_sample_history_run(out_dir)

    sample_assets_dir = tmp_path / "local_story_assets"
    sample_assets_dir.mkdir(parents=True, exist_ok=True)
    img_file = sample_assets_dir / "fx_chart_ref.png"
    pdf_file = sample_assets_dir / "economic_brief.pdf"
    wav_file = sample_assets_dir / "host_narration.wav"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 512)
    pdf_file.write_bytes(b"%PDF-1.4\n%mock-pdf\n" + b"1" * 1024)
    wav_file.write_bytes(b"RIFF0000WAVE" + b"2" * 2048)

    monkeypatch.setattr(web_server, "OUTPUT_DIR", str(out_dir))
    monkeypatch.setattr(service, "output_base_dir", str(out_dir))
    monkeypatch.setattr(service, "runs", {})
    monkeypatch.setattr(service, "translations", {})
    # Explicitly mock AGY harness unavailable -> selector MUST stay hidden
    monkeypatch.setattr(
        service,
        "get_agy_harness_status",
        lambda: {
            "available": False,
            "reason": "Standalone test mode",
            "plugin_installed": True,
            "plugin_version": "1.2.0",
            "has_project_id": False,
        },
    )

    port = _find_free_port()
    uv_config = uvicorn.Config(
        web_server.app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
    )
    server = uvicorn.Server(uv_config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    QA_SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    shot_creator = QA_SCREENSHOT_DIR / "web_ui_creator.png"
    shot_controls = QA_SCREENSHOT_DIR / "web_ui_upload_and_controls.png"

    console_errors = []
    page_errors = []

    try:
        _wait_for_port(port)
        base_url = f"http://127.0.0.1:{port}"

        with playwright_sync.sync_playwright() as p_ctx:
            browser = p_ctx.chromium.launch(
                executable_path=chrome_exe,
                headless=True,
                args=["--no-sandbox", "--disable-gpu"],
            )
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()

            # Strictly offline: fulfill external non-localhost resources (e.g. Google Fonts) cleanly
            def _offline_route(route):
                host = urllib.parse.urlparse(route.request.url).hostname or ""
                if host in ("127.0.0.1", "localhost"):
                    route.continue_()
                else:
                    route.fulfill(status=200, content_type="text/css", body="")

            page.route("**/*", _offline_route)
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            # 1. Load Studio Creator UI & verify initial RV4 defaults
            page.goto(base_url, wait_until="networkidle")
            page.wait_for_selector("#btn-start-production")
            page.wait_for_function(
                "() => document.getElementById('config-pill').textContent.includes('Selective')"
            )

            assert page.locator("#asset-tab-upload").get_attribute("aria-selected") == "true"
            # When AGY is unavailable, Harness Selector MUST stay strictly hidden
            assert page.locator("#harness-selector-row").is_hidden() is True
            assert page.locator("#override-video-scope").input_value() == "agent_selective"
            assert page.locator("#override-hero-res").input_value() == "720p"
            assert page.locator("#override-video-res").input_value() == "360p"
            assert page.locator("#override-grid-layout").input_value() == "2x2"
            assert page.locator("#override-liveliness").is_checked() is True
            assert page.locator("#override-dual-voice").is_checked() is True
            assert page.locator("#override-procedural-music").is_checked() is True
            assert page.locator("#override-sfx-ambient").is_checked() is True
            assert page.locator("#override-intro-outro").is_checked() is True
            assert page.locator("#override-bgm").is_checked() is False

            # Save Screenshot #1: Default Creator View
            page.screenshot(path=str(shot_creator), full_page=True)

            # 2. Real Multi-File Upload via set_input_files + individual chip removal
            page.locator("#asset-file-input").set_input_files([
                str(img_file),
                str(pdf_file),
                str(wav_file),
            ])
            page.wait_for_function("() => document.querySelectorAll('#uploaded-files-list .file-chip').length === 3")
            assert page.locator("#upload-count-badge").inner_text().strip() == "3"
            assert "fx_chart_ref.png" in page.locator("#uploaded-files-list").inner_text()
            assert "economic_brief.pdf" in page.locator("#uploaded-files-list").inner_text()

            # Remove 1 chip -> verify count drops to 2
            page.locator("#uploaded-files-list .file-chip button").first.click()
            page.wait_for_function("() => document.querySelectorAll('#uploaded-files-list .file-chip').length === 2")
            assert page.locator("#upload-count-badge").inner_text().strip() == "2"

            # 3. Toggle RV4 Controls & verify dynamic pill updates
            assert "6 Studio SFX Ready" in (page.locator("#sfx-library-badge").text_content() or "")
            page.locator("#override-video-scope").select_option("none")
            assert page.locator("#override-video-gen").is_checked() is False
            assert page.locator("#override-hero-res").is_disabled() is True
            assert "Code Animation Only" in (page.locator("#config-pill").text_content() or "")

            page.locator("#override-video-scope").select_option("agent_selective")
            assert page.locator("#override-video-gen").is_checked() is True
            assert page.locator("#override-hero-res").is_disabled() is False

            page.locator("#override-max-budget").fill("5.00")
            page.locator("#override-bgm").check()
            pill_text = page.locator("#config-pill").text_content() or ""
            assert "Cap: $5.00" in pill_text
            assert "Lyria BGM: ON" in pill_text

            # 4. Switch to Local Folder (Localhost) tab & trigger Scan Folder preview
            page.locator("#asset-tab-folder").click()
            assert page.locator("#asset-tab-folder").get_attribute("aria-selected") == "true"
            page.locator("#input-folder-path").fill(str(sample_assets_dir))
            page.locator("#btn-scan-folder").click()
            page.wait_for_selector("#folder-scan-preview .scan-file-item")

            preview_text = page.locator("#folder-scan-preview").inner_text()
            assert "fx_chart_ref.png" in preview_text
            assert "economic_brief.pdf" in preview_text
            assert "host_narration.wav" in preview_text
            assert page.locator("#folder-count-badge").inner_text().strip() == "3"

            # Save Screenshot #2: Local Folder Scan + Toggled RV4 Controls
            page.screenshot(path=str(shot_controls), full_page=True)

            # 5. Open Cost Breakdown Drawer -> verify visible -> close
            page.locator("#btn-open-cost-drawer").click()
            page.wait_for_selector("#cost-drawer", state="visible")
            assert page.locator("#cost-drawer").is_visible()
            page.locator("#btn-close-cost-drawer").click()
            assert page.locator("#cost-drawer-overlay").is_hidden()

            # 6. Switch to Translate Video tab -> verify seeded run available
            page.locator("button.tab-btn[data-tab='translate']").click()
            page.wait_for_selector("#tab-translate", state="visible")
            page.wait_for_function(
                f"() => Array.from(document.querySelectorAll('#translate-run-select option'))"
                f".some(o => o.value === '{seeded_folder}')"
            )
            assert page.locator("#translate-language-input").is_visible()

            browser.close()
    finally:
        server.should_exit = True
        server_thread.join(timeout=5.0)

    assert shot_creator.is_file() and shot_creator.stat().st_size > 10_000
    assert shot_controls.is_file() and shot_controls.stat().st_size > 10_000
    assert not console_errors, f"Unexpected browser console errors: {console_errors}"
    assert not page_errors, f"Unexpected browser page errors: {page_errors}"


def test_web_ui_agy_harness_selector_visible_when_available(tmp_path, monkeypatch):
    """Verifies Harness Selector renders & toggles cleanly ONLY when AGY harness is live."""
    playwright_sync = pytest.importorskip("playwright.sync_api")
    chrome_exe = detect_browser_executable()
    if not chrome_exe:
        pytest.skip("No local Chrome/Chromium executable detected.")

    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(web_server, "OUTPUT_DIR", str(out_dir))
    monkeypatch.setattr(service, "output_base_dir", str(out_dir))
    monkeypatch.setattr(service, "runs", {})
    monkeypatch.setattr(service, "translations", {})
    monkeypatch.setattr(
        service,
        "get_agy_harness_status",
        lambda: {
            "available": True,
            "reason": "Antigravity ConversationService reachable.",
            "plugin_installed": True,
            "plugin_version": "1.2.0",
            "has_project_id": True,
        },
    )

    port = _find_free_port()
    server = uvicorn.Server(
        uvicorn.Config(
            web_server.app,
            host="127.0.0.1",
            port=port,
            log_level="error",
            access_log=False,
        )
    )
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    QA_SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    shot_agy = QA_SCREENSHOT_DIR / "web_ui_agy_selector.png"
    console_errors = []
    page_errors = []

    try:
        _wait_for_port(port)
        base_url = f"http://127.0.0.1:{port}"
        with playwright_sync.sync_playwright() as p_ctx:
            browser = p_ctx.chromium.launch(
                executable_path=chrome_exe,
                headless=True,
                args=["--no-sandbox", "--disable-gpu"],
            )
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()

            def _offline_route(route):
                host = urllib.parse.urlparse(route.request.url).hostname or ""
                if host in ("127.0.0.1", "localhost"):
                    route.continue_()
                else:
                    route.fulfill(status=200, content_type="text/css", body="")

            page.route("**/*", _offline_route)
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(base_url, wait_until="networkidle")
            page.wait_for_selector("#harness-selector-row", state="visible")

            assert page.locator("#harness-selector-row").is_visible() is True
            badge_txt = page.locator("#agy-harness-badge").text_content() or ""
            assert "storyboard-studio v1.2.0" in badge_txt
            assert page.locator("#harness-radio-adk").is_checked() is True
            assert page.locator("#harness-radio-agy").is_checked() is False

            # Switch to Antigravity AGY ($0 LLM) and confirm config pill updates
            page.locator("#harness-opt-agy").click()
            assert page.locator("#harness-radio-agy").is_checked() is True
            assert "Harness: AGY ($0 LLM)" in (page.locator("#config-pill").text_content() or "")

            page.screenshot(path=str(shot_agy), full_page=True)
            browser.close()
    finally:
        server.should_exit = True
        server_thread.join(timeout=5.0)

    assert shot_agy.is_file() and shot_agy.stat().st_size > 10_000
    assert not console_errors, f"Unexpected browser console errors: {console_errors}"
    assert not page_errors, f"Unexpected browser page errors: {page_errors}"
