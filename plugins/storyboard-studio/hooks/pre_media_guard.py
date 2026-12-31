"""
PreToolUse safety & budget guard for paid Storyboard AI Studio MCP tools.

Lightweight (<50ms) stdlib-only hook:
1. Silently verifies GEMINI_API_KEY exists in process env or workspace/.env or ~/.env
   (NEVER prints, logs, or includes the key value in output).
2. If the tool call targets a `run_dir` containing `cost_report.json` with
   `budget_status.enforce_hard_cap == True` and `total_cost_usd >= max_run_usd`,
   blocks the paid media call cleanly.
3. Emits strictly valid camelCase protojson (`{"decision": "allow"}` or
   `{"decision": "deny", "reason": "..."}`) on stdout and exits 0.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

_ENV_KEY_RE = re.compile(r"^\s*(?:export\s+)?GEMINI_API_KEY\s*=\s*(.+?)\s*$")


def _emit(decision: str, reason: Optional[str] = None) -> None:
    payload: Dict[str, Any] = {"decision": decision}
    if reason:
        payload["reason"] = reason
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _dotenv_has_gemini_key(dotenv_path: Path) -> bool:
    if not dotenv_path.is_file():
        return False
    try:
        with dotenv_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                match = _ENV_KEY_RE.match(stripped)
                if match:
                    val = match.group(1).strip().strip('"').strip("'")
                    if val:
                        return True
    except OSError:
        return False
    return False


def _has_gemini_api_key(search_dirs: Iterable[Path]) -> bool:
    env_val = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_val:
        return True
    seen: set[str] = set()
    for base_dir in search_dirs:
        try:
            resolved = base_dir.resolve()
        except OSError:
            continue
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        if _dotenv_has_gemini_key(resolved / ".env"):
            return True
    return False


def _check_hard_budget_cap(run_dir: Optional[str]) -> Optional[str]:
    if not run_dir:
        return None
    cost_path = Path(run_dir) / "cost_report.json"
    if not cost_path.is_file():
        return None
    try:
        data = json.loads(cost_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None

    budget = data.get("budget_status") or {}
    if not isinstance(budget, dict):
        return None
    enforce = bool(budget.get("enforce_hard_cap", False))
    max_usd = budget.get("max_run_usd")
    total_usd = data.get("total_cost_usd", data.get("total_usd", 0.0))

    if enforce and max_usd is not None:
        try:
            spent = float(total_usd)
            cap = float(max_usd)
        except (TypeError, ValueError):
            return None
        if spent >= cap:
            return (
                f"Hard budget cap reached for run '{Path(run_dir).name}': "
                f"${spent:.4f} >= ${cap:.2f} USD (enforce_hard_cap=true in cost_report.json). "
                "Raise budget.max_run_usd or set enforce_hard_cap=false before continuing."
            )
    return None


def evaluate_hook_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluates a camelCase PreToolUse stdin payload and returns protojson decision dict."""
    search_dirs = []
    cwd_val = payload.get("cwd")
    if isinstance(cwd_val, str) and cwd_val.strip():
        search_dirs.append(Path(cwd_val))
    ws_paths = payload.get("workspacePaths")
    if isinstance(ws_paths, list):
        for ws_path in ws_paths:
            if isinstance(ws_path, str) and ws_path.strip():
                search_dirs.append(Path(ws_path))
    search_dirs.append(Path.cwd())
    if os.environ.get("STORYBOARD_HOOK_SKIP_HOME_DOTENV") != "1":
        search_dirs.append(Path.home())

    if not _has_gemini_api_key(search_dirs):
        return {
            "decision": "deny",
            "reason": (
                "GEMINI_API_KEY was not detected in the environment or .env file. "
                "Set GEMINI_API_KEY in workspace .env or ~/.env before invoking paid media tools."
            ),
        }

    tool_call = payload.get("toolCall") if isinstance(payload.get("toolCall"), dict) else {}
    tool_args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}
    run_dir = tool_args.get("run_dir") or tool_args.get("output_dir")
    if isinstance(run_dir, str) and run_dir.strip():
        cap_reason = _check_hard_budget_cap(run_dir.strip())
        if cap_reason:
            return {"decision": "deny", "reason": cap_reason}

    return {"decision": "allow"}


def main() -> int:
    raw = sys.stdin.read().strip()
    if not raw:
        payload: Dict[str, Any] = {}
    else:
        try:
            parsed = json.loads(raw)
            payload = parsed if isinstance(parsed, dict) else {}
        except ValueError:
            payload = {}

    result = evaluate_hook_payload(payload)
    _emit(result["decision"], result.get("reason"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
