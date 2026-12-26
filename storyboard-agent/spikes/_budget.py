"""Shared budget ledger, pricing calculator, and GenAI client helper for Phase-0 spikes.

Strictly enforces the hard <= $0.45 USD cumulative live spend ceiling across all
four Phase-0 experiments and records every live call to outputs/budget_ledger.json.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from google import genai

SPIKES_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = SPIKES_DIR / "outputs"
LEDGER_PATH = OUTPUTS_DIR / "budget_ledger.json"
HARD_BUDGET_CAP_USD = 0.45

# Paid-tier Google AI Studio pricing (USD per 1M tokens or flat per asset).
# Reference: ai.google.dev/gemini-api/docs/pricing (Dec 2026).
MODEL_PRICING: Dict[str, Dict[str, float]] = {
    "gemini-4-neon": {
        "input_per_1m": 3.00,
        "output_per_1m": 15.00,
    },
    "gemini-4-helium": {
        "input_per_1m": 1.50,
        "output_per_1m": 7.50,
    },
    "gemini-nano-banana-3": {
        "input_per_1m": 3.60,
        "output_per_1m": 21.60,
        "image_output_per_1m": 30.00,
        "image_1k_usd": 0.0336,
        "image_2k_usd": 0.0504,
    },
    "gemini-omni-1.2-flash": {
        "input_per_1m": 1.50,
        "output_per_1m": 9.00,
        "video_output_per_1m": 12.00,
        "fallback_360p_per_sec": 0.035,
        "fallback_720p_per_sec": 0.070,
    },
    "gemini-omni-1.1-flash": {
        "input_per_1m": 1.50,
        "output_per_1m": 9.00,
        "video_output_per_1m": 12.00,
        "fallback_360p_per_sec": 0.035,
    },
    "gemini-transcribe-1": {
        "input_per_1m": 3.50,
        "output_per_1m": 21.00,
    },
    "lyria-3.5": {
        "per_track_usd": 0.08,
    },
}


def load_api_key() -> str:
    """Loads GEMINI_API_KEY from environment or known project .env files."""
    repo_root = SPIKES_DIR.parent.parent
    for env_path in (
        repo_root / ".env",
        repo_root / "storyboard-agent" / ".env",
        repo_root / "genai-pipeline" / ".env",
    ):
        if env_path.exists():
            load_dotenv(env_path, override=False)
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured in environment or .env.")
    return api_key


def make_client(api_version: Optional[str] = None, timeout_ms: int = 300_000) -> genai.Client:
    """Creates an explicit Google AI Studio genai.Client pinned to optional api_version."""
    http_opts: Dict[str, Any] = {"timeout": timeout_ms}
    if api_version:
        http_opts["api_version"] = api_version
    return genai.Client(api_key=load_api_key(), http_options=http_opts)


def _read_ledger() -> Dict[str, Any]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if not LEDGER_PATH.exists():
        return {"hard_cap_usd": HARD_BUDGET_CAP_USD, "total_usd": 0.0, "entries": []}
    with LEDGER_PATH.open("r", encoding="utf-8") as ledger_file:
        return json.load(ledger_file)


def _write_ledger(data: Dict[str, Any]) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    data["total_usd"] = round(sum(float(e["cost_usd"]) for e in data["entries"]), 6)
    with LEDGER_PATH.open("w", encoding="utf-8") as ledger_file:
        json.dump(data, ledger_file, indent=2)


def get_cumulative_usd() -> float:
    """Returns exact cumulative USD recorded across all spike runs so far."""
    return float(_read_ledger().get("total_usd", 0.0))


def assert_budget_available(estimated_next_usd: float, label: str) -> None:
    """Raises RuntimeError if executing the next live call could breach HARD_BUDGET_CAP_USD."""
    spent = get_cumulative_usd()
    if spent + estimated_next_usd > HARD_BUDGET_CAP_USD:
        raise RuntimeError(
            f"Budget guard blocked '{label}': spent=${spent:.5f} + est=${estimated_next_usd:.5f} "
            f"> cap=${HARD_BUDGET_CAP_USD:.2f}"
        )


def compute_text_cost_usd(
    model: str,
    prompt_tokens: int,
    candidates_tokens: int,
    thoughts_tokens: int,
    total_tokens: int,
) -> float:
    """Computes exact USD for standard text/thinking/multimodal GenerateContent calls."""
    rates = MODEL_PRICING[model]
    # In Gemini API, thoughts_token_count is usually separate from candidates_token_count.
    # Avoid double counting only if total_tokens == prompt + candidates and thoughts > 0.
    if thoughts_tokens > 0 and total_tokens == (prompt_tokens + candidates_tokens):
        billable_output = candidates_tokens
    else:
        billable_output = candidates_tokens + thoughts_tokens
    return (
        (prompt_tokens / 1_000_000.0) * rates["input_per_1m"]
        + (billable_output / 1_000_000.0) * rates["output_per_1m"]
    )


def record_entry(
    experiment: str,
    call_label: str,
    model: str,
    cost_usd: float,
    details: Dict[str, Any],
) -> Dict[str, Any]:
    """Appends one live call to the persistent budget ledger and returns the entry."""
    ledger = _read_ledger()
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": experiment,
        "call_label": call_label,
        "model": model,
        "cost_usd": round(float(cost_usd), 6),
        "details": details,
    }
    ledger["entries"].append(entry)
    _write_ledger(ledger)
    return entry


def extract_usage_dict(usage_metadata: Any) -> Dict[str, int]:
    """Normalizes google.genai GenerateContentResponseUsageMetadata into plain ints."""
    if usage_metadata is None:
        return {
            "prompt_token_count": 0,
            "candidates_token_count": 0,
            "thoughts_token_count": 0,
            "total_token_count": 0,
        }
    return {
        "prompt_token_count": int(getattr(usage_metadata, "prompt_token_count", 0) or 0),
        "candidates_token_count": int(getattr(usage_metadata, "candidates_token_count", 0) or 0),
        "thoughts_token_count": int(getattr(usage_metadata, "thoughts_token_count", 0) or 0),
        "total_token_count": int(getattr(usage_metadata, "total_token_count", 0) or 0),
    }
