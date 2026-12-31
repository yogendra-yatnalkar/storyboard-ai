"""JSON-in / JSON-out CLI mirror of ``core.media_gateway`` (all 21 ``sb_*`` tools).

Usage:
    python storyboard-agent/tool_cli.py list
    python storyboard-agent/tool_cli.py sb_init_run --args-json '{"title": "UPI"}'
    python storyboard-agent/tool_cli.py sb_get_cost_report --args-file args.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

_AGENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _AGENT_DIR not in sys.path:
    sys.path.insert(0, _AGENT_DIR)

from core import media_gateway as gw  # noqa: E402  # pylint: disable=wrong-import-position


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser supporting ``list`` and all 21 ``sb_*`` gateway operations."""
    parser = argparse.ArgumentParser(
        prog="tool_cli.py",
        description="JSON-in / JSON-out CLI for Storyboard AI Studio non-LLM media tools.",
    )
    parser.add_argument(
        "operation",
        choices=["list", *sorted(gw.GATEWAY_OPERATIONS.keys())],
        help="Gateway operation name (or 'list' to print all available tool names).",
    )
    parser.add_argument(
        "--args-json",
        default=None,
        help="JSON object of keyword arguments for the operation.",
    )
    parser.add_argument(
        "--args-file",
        default=None,
        help="Path to a UTF-8 JSON file containing keyword arguments for the operation.",
    )
    return parser


def _load_args_payload(args_json: Optional[str], args_file: Optional[str]) -> Dict[str, Any]:
    if args_json and args_file:
        raise ValueError("Specify at most one of --args-json or --args-file.")
    if args_file:
        raw = Path(args_file).read_text(encoding="utf-8")
        parsed = json.loads(raw)
    elif args_json:
        parsed = json.loads(args_json)
    else:
        parsed = {}
    if not isinstance(parsed, dict):
        raise ValueError("Arguments payload must be a JSON object.")
    return parsed


def run_cli(argv: Optional[Sequence[str]] = None) -> Tuple[int, Dict[str, Any]]:
    """Execute one CLI command and return ``(exit_code, result_dict)``."""
    gw.load_environment_silently()
    parser = build_parser()
    parsed_args = parser.parse_args(argv)

    if parsed_args.operation == "list":
        return 0, {"status": "ok", "operations": sorted(gw.GATEWAY_OPERATIONS.keys())}

    try:
        kwargs = _load_args_payload(parsed_args.args_json, parsed_args.args_file)
    except (OSError, ValueError) as exc:
        return 2, {"status": "error", "error": f"Invalid arguments: {exc}"}

    func = gw.GATEWAY_OPERATIONS[parsed_args.operation]
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = func(**kwargs)
        exit_code = 0 if result.get("status") not in ("error",) else 1
        return exit_code, result
    except (gw.BudgetExceededError, gw.VideoCallLimitExceededError) as exc:
        return 3, {"status": "blocked", "error": str(exc)}
    except Exception as exc:  # pylint: disable=broad-exception-caught
        return 1, {"status": "error", "error": str(exc)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entrypoint printing strictly valid JSON to stdout."""
    exit_code, payload = run_cli(argv)
    print(json.dumps(payload, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
