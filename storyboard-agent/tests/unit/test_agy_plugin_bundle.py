"""
Offline Validation Test Suite for the Storyboard AI Studio Antigravity Plugin Bundle
(`plugins/storyboard-studio/`), Workspace Registration (`.agents/plugins.json`),
Safety/Budget Hook (`hooks/pre_media_guard.py`), and Global Installer (`scripts/install_agy_plugin.py`).

Zero live network or Gemini API calls ($0.00 spend).
"""
import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict

import yaml

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[3]
PLUGIN_DIR = PROJECT_ROOT / "plugins" / "storyboard-studio"
AGENTS_PLUGINS_JSON = PROJECT_ROOT / ".agents" / "plugins.json"
HOOK_SCRIPT = PLUGIN_DIR / "hooks" / "pre_media_guard.py"
INSTALLER_SCRIPT = PROJECT_ROOT / "scripts" / "install_agy_plugin.py"

ALLOWED_PLUGIN_JSON_FIELDS = {
    "name",
    "displayName",
    "description",
    "version",
    "logo",
    "suggestedPrompts",
}

EXPECTED_SKILLS = {
    "storyboard-director": [
        "references/production_plan_schema.md",
        "references/narration_style_guide.md",
    ],
    "storyboard-scene-producer": [
        "references/vision_qa_rubric.md",
    ],
    "storyboard-liveliness-coder": [
        "references/motion_primitives_api.md",
    ],
    "storyboard-music-composer": [
        "references/music_primitives_api.md",
    ],
    "storyboard-translator": [],
}


def _load_installer_module():
    spec = importlib.util.spec_from_file_location("install_agy_plugin", str(INSTALLER_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_frontmatter(skill_md: Path) -> Dict[str, object]:
    text = skill_md.read_text(encoding="utf-8")
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
    assert match is not None, f"Missing YAML frontmatter in {skill_md}"
    parsed = yaml.safe_load(match.group(1))
    assert isinstance(parsed, dict), f"Frontmatter must be a YAML mapping in {skill_md}"
    return parsed


# ---------------------------------------------------------------------------
# 1. Plugin Manifest, Workspace Registration, Logo & Rules
# ---------------------------------------------------------------------------

def test_plugin_json_strict_schema_and_logo():
    manifest_path = PLUGIN_DIR / "plugin.json"
    assert manifest_path.is_file()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert set(data.keys()).issubset(ALLOWED_PLUGIN_JSON_FIELDS), (
        f"Disallowed top-level fields in plugin.json: {set(data.keys()) - ALLOWED_PLUGIN_JSON_FIELDS}"
    )
    assert data["name"] == "storyboard-studio"
    assert data["displayName"] == "Storyboard AI Studio"
    assert data["version"] == "1.2.0"
    assert isinstance(data["description"], str) and len(data["description"]) >= 30
    assert "dual-voice" in data["description"].lower()
    assert "music" in data["description"].lower()
    assert data["logo"] == "assets/logo.svg"
    assert isinstance(data["suggestedPrompts"], list)
    assert len(data["suggestedPrompts"]) == 3
    assert all(isinstance(prompt, str) and prompt.strip() for prompt in data["suggestedPrompts"])

    logo_path = PLUGIN_DIR / data["logo"]
    assert logo_path.is_file()
    root = ET.fromstring(logo_path.read_text(encoding="utf-8"))
    assert root.tag.endswith("svg")
    assert root.attrib.get("viewBox") == "0 0 128 128"
    assert root.attrib.get("width") == "128"
    assert root.attrib.get("height") == "128"
    # Verify outer background frame maintains >=10% safe margin (>=12.8px)
    rects = [el for el in root.iter() if el.tag.endswith("rect")]
    assert rects
    assert float(rects[0].attrib["x"]) >= 12.8
    assert float(rects[0].attrib["y"]) >= 12.8


def test_workspace_plugins_json_registers_storyboard_studio():
    assert AGENTS_PLUGINS_JSON.is_file()
    data = json.loads(AGENTS_PLUGINS_JSON.read_text(encoding="utf-8"))
    entries = data.get("entries")
    assert isinstance(entries, list) and len(entries) >= 1

    entry = entries[0]
    rel_path = entry["path"]
    assert not os.path.isabs(rel_path), "Workspace plugins.json must use a workspace-relative path"
    resolved_dir = (PROJECT_ROOT / rel_path).resolve()
    assert (resolved_dir / "storyboard-studio" / "plugin.json").is_file()
    assert "storyboard-studio" in entry.get("include_only", [])


def test_mcp_config_and_hooks_json_valid():
    mcp_data = json.loads((PLUGIN_DIR / "mcp_config.json").read_text(encoding="utf-8"))
    servers = mcp_data.get("mcpServers") or {}
    assert "storyboard_studio_tools" in servers
    srv = servers["storyboard_studio_tools"]
    assert srv["command"]
    assert isinstance(srv["args"], list) and srv["args"][0].endswith("storyboard-agent/mcp_server.py")

    hooks_data = json.loads((PLUGIN_DIR / "hooks.json").read_text(encoding="utf-8"))
    assert "storyboard-media-guard" in hooks_data
    pre_groups = hooks_data["storyboard-media-guard"].get("PreToolUse") or []
    assert len(pre_groups) == 1
    matcher = re.compile(pre_groups[0]["matcher"])
    for billed_tool in (
        "sb_generate_grid",
        "sb_generate_omni_motion",
        "sb_tts_and_align_scene",
        "sb_assemble_master",
        "sb_translate_video",
        "mcp_storyboard_studio_tools_sb_generate_grid",
    ):
        assert matcher.search(billed_tool), f"Matcher failed to match billed tool '{billed_tool}'"
    # Non-billed local tools (incl. $0 procedural music) should NOT trigger paid guard
    assert matcher.search("sb_slice_grid") is None
    assert matcher.search("sb_audit_video") is None
    assert matcher.search("sb_render_procedural_music") is None

    handler = pre_groups[0]["hooks"][0]
    assert handler["type"] == "command"
    assert "pre_media_guard.py" in handler["command"]


def test_rules_readme_skills_and_workflow_integrity():
    readme = PLUGIN_DIR / "README.md"
    assert readme.is_file() and "Stdio" in readme.read_text(encoding="utf-8")

    rules_file = PLUGIN_DIR / "rules" / "AGENTS.md"
    assert rules_file.is_file()
    rules_text = rules_file.read_text(encoding="utf-8")
    assert len(rules_text.encode("utf-8")) < 24_000
    for marker in ("GEMINI_API_KEY", "zero_text_in_image_gen", "HITL", "read_file", "cost_report.json"):
        assert marker in rules_text, f"Missing standing invariant '{marker}' in rules/AGENTS.md"

    # Validate all 4 skills, YAML frontmatter, reference files, and relative links
    for skill_name, expected_refs in EXPECTED_SKILLS.items():
        skill_dir = PLUGIN_DIR / "skills" / skill_name
        skill_md = skill_dir / "SKILL.md"
        assert skill_md.is_file(), f"Missing {skill_md}"
        frontmatter = _parse_frontmatter(skill_md)
        assert frontmatter.get("name") == skill_name
        assert isinstance(frontmatter.get("description"), str) and len(frontmatter["description"].strip()) >= 30

        body = skill_md.read_text(encoding="utf-8")
        for ref_rel in expected_refs:
            ref_path = skill_dir / ref_rel
            assert ref_path.is_file(), f"Missing skill reference doc: {ref_path}"
            assert ref_rel in body, f"{skill_md} should link to {ref_rel}"

    # Verify scene-producer documents BOTH $0 AGY image-generator, sb_generate_grid, and dual-voice TTS args
    scene_skill_text = (PLUGIN_DIR / "skills" / "storyboard-scene-producer" / "SKILL.md").read_text(encoding="utf-8")
    for token in ("image-generator", "sb_generate_grid", "beat_speakers", "beat_styles", "speaking_rate"):
        assert token in scene_skill_text, f"Missing '{token}' in storyboard-scene-producer/SKILL.md"

    # Verify director encodes RV6 human storytelling, hook-first ultra-lean Omni, and $0 music
    director_text = (PLUGIN_DIR / "skills" / "storyboard-director" / "SKILL.md").read_text(encoding="utf-8")
    for token in (
        "guarantee_opening_hook_omni",
        "0.12",
        "Host",
        "CoHost",
        "storyboard-music-composer",
        "sb_render_procedural_music",
    ):
        assert token in director_text, f"Missing RV6 rule '{token}' in storyboard-director/SKILL.md"

    # Verify music-composer documents Tool #21 & all 5 mood presets
    music_skill_text = (
        PLUGIN_DIR / "skills" / "storyboard-music-composer" / "SKILL.md"
    ).read_text(encoding="utf-8")
    music_ref_text = (
        PLUGIN_DIR / "skills" / "storyboard-music-composer" / "references" / "music_primitives_api.md"
    ).read_text(encoding="utf-8")
    assert "sb_render_procedural_music" in music_skill_text
    for mood in (
        "playful_anecdote",
        "curious_explainer",
        "dramatic_tension",
        "warm_uplifting",
        "rhythmic_poem",
    ):
        assert mood in music_skill_text and mood in music_ref_text

    # Verify README mentions 5 skills and 21 sb_* tools
    readme_text = readme.read_text(encoding="utf-8")
    assert "21" in readme_text and "5 Progressive-Disclosure Skills" in readme_text

    # Verify exact 21/21 MCP tool parity between mcp_server.py and plugin skills
    mcp_server_py = PROJECT_ROOT / "storyboard-agent" / "mcp_server.py"
    assert mcp_server_py.is_file()
    mcp_tools = set(re.findall(r'@server\.tool\(name="(sb_[a-z0-9_]+)"\)', mcp_server_py.read_text(encoding="utf-8")))
    assert len(mcp_tools) == 21, f"Expected 21 sb_* MCP tools, found {len(mcp_tools)}: {sorted(mcp_tools)}"
    assert "sb_render_procedural_music" in mcp_tools
    combined_skill_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (PLUGIN_DIR / "skills").rglob("*.md")
    )
    missing_from_skills = sorted(tool for tool in mcp_tools if tool not in combined_skill_text)
    assert not missing_from_skills, f"MCP tools missing from plugin skills: {missing_from_skills}"

    # Verify optional run_workflow template parses cleanly with top-level await
    workflow_file = PLUGIN_DIR / "workflows" / "produce_chapters.py"
    assert workflow_file.is_file()
    wf_src = workflow_file.read_text(encoding="utf-8")
    compile(wf_src, str(workflow_file), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    for token in ("parallel(", "pipeline(", "phase(", "with_budget(", 'model="inherit"'):
        assert token in wf_src, f"Expected workflow primitive '{token}' in produce_chapters.py"


# ---------------------------------------------------------------------------
# 2. PreToolUse Safety & Budget Guard Hook Behavioral Tests
# ---------------------------------------------------------------------------

def _run_guard_hook(payload: Dict[str, object], env_overrides: Dict[str, str]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env["STORYBOARD_HOOK_SKIP_HOME_DOTENV"] = "1"
    env.update(env_overrides)
    return subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
        cwd=str(PLUGIN_DIR),
        timeout=10,
        check=False,
    )


def test_pre_media_guard_denies_when_api_key_missing(tmp_path):
    payload = {
        "hookEventName": "PreToolUse",
        "cwd": str(tmp_path),
        "workspacePaths": [str(tmp_path)],
        "toolCall": {"name": "sb_generate_grid", "args": {"run_dir": str(tmp_path)}},
    }
    proc = _run_guard_hook(payload, {})
    assert proc.returncode == 0
    out = json.loads(proc.stdout)
    assert set(out.keys()).issubset({"decision", "reason"})
    assert out["decision"] == "deny"
    assert "GEMINI_API_KEY" in out["reason"]


def test_pre_media_guard_allows_with_env_or_dotenv_and_never_leaks_secret(tmp_path):
    fake_secret = "AIzaSy-SUPER-SECRET-TEST-KEY-987654321"

    # Case 1: Key in environment variable
    payload = {
        "hookEventName": "PreToolUse",
        "cwd": str(tmp_path),
        "workspacePaths": [str(tmp_path)],
        "toolCall": {"name": "sb_generate_omni_motion", "args": {"run_dir": str(tmp_path)}},
    }
    proc_env = _run_guard_hook(payload, {"GEMINI_API_KEY": fake_secret})
    assert proc_env.returncode == 0
    out_env = json.loads(proc_env.stdout)
    assert out_env == {"decision": "allow"}
    assert fake_secret not in proc_env.stdout
    assert fake_secret not in proc_env.stderr

    # Case 2: Key only in workspace .env file
    (tmp_path / ".env").write_text(f"GEMINI_API_KEY={fake_secret}\n", encoding="utf-8")
    proc_dotenv = _run_guard_hook(payload, {})
    assert proc_dotenv.returncode == 0
    out_dotenv = json.loads(proc_dotenv.stdout)
    assert out_dotenv == {"decision": "allow"}
    assert fake_secret not in proc_dotenv.stdout
    assert fake_secret not in proc_dotenv.stderr


def test_pre_media_guard_enforces_hard_budget_cap_only_when_enabled(tmp_path):
    run_dir = tmp_path / "run_01"
    run_dir.mkdir()
    fake_secret = "AIzaSy-BUDGET-TEST-KEY-12345"

    # Hard cap exceeded -> DENY
    (run_dir / "cost_report.json").write_text(
        json.dumps({
            "run_id": "run_01",
            "total_cost_usd": 5.05,
            "budget_status": {"max_run_usd": 5.00, "enforce_hard_cap": True},
        }),
        encoding="utf-8",
    )
    payload = {
        "hookEventName": "PreToolUse",
        "cwd": str(tmp_path),
        "toolCall": {"name": "sb_generate_omni_motion", "args": {"run_dir": str(run_dir)}},
    }
    proc_deny = _run_guard_hook(payload, {"GEMINI_API_KEY": fake_secret})
    assert proc_deny.returncode == 0
    out_deny = json.loads(proc_deny.stdout)
    assert set(out_deny.keys()).issubset({"decision", "reason"})
    assert out_deny["decision"] == "deny"
    assert "budget cap" in out_deny["reason"].lower()
    assert fake_secret not in proc_deny.stdout

    # Soft cap only (enforce_hard_cap=False) -> ALLOW
    (run_dir / "cost_report.json").write_text(
        json.dumps({
            "run_id": "run_01",
            "total_cost_usd": 5.05,
            "budget_status": {"max_run_usd": 5.00, "enforce_hard_cap": False},
        }),
        encoding="utf-8",
    )
    proc_allow = _run_guard_hook(payload, {"GEMINI_API_KEY": fake_secret})
    assert proc_allow.returncode == 0
    assert json.loads(proc_allow.stdout) == {"decision": "allow"}


# ---------------------------------------------------------------------------
# 3. Global Installer Script (`scripts/install_agy_plugin.py`) Tests
# ---------------------------------------------------------------------------

def test_install_agy_plugin_copies_resolves_paths_and_never_touches_config_json(tmp_path):
    installer = _load_installer_module()
    target_root = tmp_path / "gemini_config"
    target_plugin = target_root / "plugins" / "storyboard-studio"

    # Check fails before install
    ok_before, issues_before = installer.check_installation(target_dir=target_plugin)
    assert ok_before is False
    assert issues_before

    # Install via CLI main()
    exit_code = installer.main(["--target", str(target_plugin), "--python", sys.executable])
    assert exit_code == 0

    # Check succeeds after install
    assert installer.main(["--target", str(target_plugin), "--check"]) == 0
    ok_after, issues_after = installer.check_installation(target_dir=target_plugin)
    assert ok_after is True
    assert not issues_after

    # Verify mcp_config.json resolved to absolute paths
    installed_mcp = json.loads((target_plugin / "mcp_config.json").read_text(encoding="utf-8"))
    srv = installed_mcp["mcpServers"]["storyboard_studio_tools"]
    assert os.path.isabs(srv["command"])
    assert os.path.isabs(srv["args"][0])
    assert Path(srv["args"][0]).name == "mcp_server.py"

    # Verify hooks.json resolved absolute python executable
    installed_hooks = json.loads((target_plugin / "hooks.json").read_text(encoding="utf-8"))
    cmd = installed_hooks["storyboard-media-guard"]["PreToolUse"][0]["hooks"][0]["command"]
    assert str(Path(sys.executable).resolve()) in cmd

    # Critical safety invariant: NEVER creates or modifies config.json
    assert not (target_root / "config.json").exists()
    assert not (target_plugin / "config.json").exists()
