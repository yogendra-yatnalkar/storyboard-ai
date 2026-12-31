"""
Global Installer & Sync Checker for the Storyboard AI Studio Antigravity Plugin.

Copies `plugins/storyboard-studio/` into `%USERPROFILE%\\.gemini\\config\\plugins\\storyboard-studio/`
(or a custom `--target` directory), resolving portable relative paths in `mcp_config.json`
and `hooks.json` to absolute local paths (`~/miniconda3/python.exe` and
`<repo>/storyboard-agent/mcp_server.py`).

Safety invariant: NEVER reads, creates, or modifies `~/.gemini/config/config.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PLUGIN_DIR = REPO_ROOT / "plugins" / "storyboard-studio"
DEFAULT_INSTALL_DIR = Path.home() / ".gemini" / "config" / "plugins" / "storyboard-studio"
MCP_SERVER_SCRIPT = REPO_ROOT / "storyboard-agent" / "mcp_server.py"


def resolve_default_python() -> str:
    """Prefers `~/miniconda3/python.exe` (project Python rule), falling back to `sys.executable`."""
    conda_win = Path.home() / "miniconda3" / "python.exe"
    if conda_win.is_file():
        return str(conda_win.resolve())
    conda_posix = Path.home() / "miniconda3" / "bin" / "python"
    if conda_posix.is_file():
        return str(conda_posix.resolve())
    return str(Path(sys.executable).resolve())


def build_resolved_mcp_config(python_exe: str, mcp_server_path: Path) -> Dict[str, object]:
    """Builds `mcp_config.json` with resolved absolute local paths (Stdio transport)."""
    return {
        "mcpServers": {
            "storyboard_studio_tools": {
                "command": str(Path(python_exe).resolve()),
                "args": [str(mcp_server_path.resolve())],
                "env": {
                    "PYTHONUNBUFFERED": "1",
                },
            }
        }
    }


def build_resolved_hooks_config(source_hooks: Dict[str, object], python_exe: str) -> Dict[str, object]:
    """Resolves `python hooks/pre_media_guard.py` to use the absolute Python executable cleanly."""
    resolved = json.loads(json.dumps(source_hooks))
    py_quoted = f'"{Path(python_exe).resolve()}"'
    for hook_spec in resolved.values():
        if not isinstance(hook_spec, dict):
            continue
        for group in hook_spec.get("PreToolUse", []) or []:
            if not isinstance(group, dict):
                continue
            for handler in group.get("hooks", []) or []:
                if isinstance(handler, dict) and isinstance(handler.get("command"), str):
                    cmd = handler["command"]
                    if cmd.startswith("python "):
                        handler["command"] = f"{py_quoted} {cmd[len('python '):]}"
    return resolved


def _sync_tree_in_place(source_dir: Path, target_dir: Path) -> None:
    """Copies source_dir into target_dir in-place (safe when an IDE holds a dir handle on Windows)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)

    # Remove stale files that no longer exist in source_dir without unlinking target_dir itself
    source_rel_files = {
        path.relative_to(source_dir)
        for path in source_dir.rglob("*")
        if path.is_file()
    }
    for existing in sorted(target_dir.rglob("*"), reverse=True):
        rel = existing.relative_to(target_dir)
        if existing.is_file() and rel not in source_rel_files:
            try:
                existing.unlink()
            except OSError:
                pass
        elif existing.is_dir() and not (source_dir / rel).is_dir():
            try:
                existing.rmdir()
            except OSError:
                pass


def install_plugin(
    *,
    source_dir: Path = SOURCE_PLUGIN_DIR,
    target_dir: Path = DEFAULT_INSTALL_DIR,
    python_exe: str | None = None,
    mcp_server_path: Path = MCP_SERVER_SCRIPT,
) -> Dict[str, object]:
    """Installs or updates the plugin bundle cleanly into `target_dir`."""
    if not source_dir.is_dir() or not (source_dir / "plugin.json").is_file():
        raise FileNotFoundError(f"Source plugin directory invalid: {source_dir}")

    resolved_python = python_exe or resolve_default_python()
    target_dir = Path(target_dir).resolve()
    _sync_tree_in_place(source_dir, target_dir)

    # Rewrite mcp_config.json with absolute local Stdio paths
    mcp_cfg = build_resolved_mcp_config(resolved_python, mcp_server_path)
    (target_dir / "mcp_config.json").write_text(
        json.dumps(mcp_cfg, indent=2) + "\n",
        encoding="utf-8",
    )

    # Rewrite hooks.json with absolute Python path while keeping relative hook script path
    hooks_file = target_dir / "hooks.json"
    if hooks_file.is_file():
        raw_hooks = json.loads(hooks_file.read_text(encoding="utf-8"))
        resolved_hooks = build_resolved_hooks_config(raw_hooks, resolved_python)
        hooks_file.write_text(json.dumps(resolved_hooks, indent=2) + "\n", encoding="utf-8")

    return {
        "status": "INSTALLED",
        "source_dir": str(source_dir.resolve()),
        "target_dir": str(target_dir),
        "python": str(Path(resolved_python).resolve()),
        "mcp_server": str(mcp_server_path.resolve()),
    }


def check_installation(
    *,
    source_dir: Path = SOURCE_PLUGIN_DIR,
    target_dir: Path = DEFAULT_INSTALL_DIR,
) -> Tuple[bool, List[str]]:
    """Checks whether `target_dir` contains a valid, synced plugin bundle with resolved paths."""
    issues: List[str] = []
    target_dir = Path(target_dir).resolve()

    if not target_dir.is_dir():
        return False, [f"Target plugin directory does not exist: {target_dir}"]

    required_files = [
        "plugin.json",
        "mcp_config.json",
        "hooks.json",
        "hooks/pre_media_guard.py",
        "rules/AGENTS.md",
        "assets/logo.svg",
        "README.md",
        "skills/storyboard-director/SKILL.md",
        "skills/storyboard-scene-producer/SKILL.md",
        "skills/storyboard-liveliness-coder/SKILL.md",
        "skills/storyboard-music-composer/SKILL.md",
        "skills/storyboard-music-composer/references/music_primitives_api.md",
        "skills/storyboard-translator/SKILL.md",
    ]
    for rel in required_files:
        if not (target_dir / rel).is_file():
            issues.append(f"Missing installed file: {rel}")

    mcp_path = target_dir / "mcp_config.json"
    if mcp_path.is_file():
        try:
            mcp_data = json.loads(mcp_path.read_text(encoding="utf-8"))
            srv = (mcp_data.get("mcpServers") or {}).get("storyboard_studio_tools") or {}
            cmd = srv.get("command", "")
            args_list = srv.get("args") or []
            if not cmd or not os.path.isabs(cmd):
                issues.append(f"mcp_config.json command is not an absolute path: '{cmd}'")
            if not args_list or not os.path.isabs(args_list[0]):
                issues.append(f"mcp_config.json args[0] is not an absolute path: {args_list}")
        except (OSError, ValueError) as exc:
            issues.append(f"Invalid mcp_config.json: {exc}")

    # Verify plugin.json matches source version
    src_manifest = source_dir / "plugin.json"
    dst_manifest = target_dir / "plugin.json"
    if src_manifest.is_file() and dst_manifest.is_file():
        try:
            src_v = json.loads(src_manifest.read_text(encoding="utf-8")).get("version")
            dst_v = json.loads(dst_manifest.read_text(encoding="utf-8")).get("version")
            if src_v != dst_v:
                issues.append(f"Plugin version mismatch: installed={dst_v} vs source={src_v}")
        except (OSError, ValueError) as exc:
            issues.append(f"Invalid plugin.json: {exc}")

    return len(issues) == 0, issues


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install or verify the Storyboard AI Studio Antigravity plugin bundle."
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=DEFAULT_INSTALL_DIR,
        help="Destination plugin directory (default: ~/.gemini/config/plugins/storyboard-studio)",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=None,
        help="Explicit Python executable path for mcp_config.json (defaults to ~/miniconda3/python.exe)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether the installed plugin at --target is present and valid (no modifications).",
    )
    args = parser.parse_args(argv)

    if args.check:
        ok, issues = check_installation(target_dir=args.target)
        print(json.dumps({"ok": ok, "target": str(args.target.resolve()), "issues": issues}, indent=2))
        return 0 if ok else 1

    result = install_plugin(target_dir=args.target, python_exe=args.python)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
