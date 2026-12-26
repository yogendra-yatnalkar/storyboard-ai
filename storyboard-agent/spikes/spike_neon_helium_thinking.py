"""Experiment 1: Verify gemini-4-neon (xhigh) and gemini-4-helium (medium) thinking.

Tests:
1. Whether google-genai 2.31.0 accepts thinking_level="xhigh" via ThinkingConfig
   (despite UserWarning from ThinkingLevel enum) AND whether the Gemini API server
   actually executes xhigh reasoning and returns thoughts_token_count > 0.
2. Whether gemini-4-helium with thinking_level="medium" returns clean output and
   usage_metadata.thoughts_token_count.
3. Also inspects SDK warning / enum behavior so core-infra knows the exact clean pattern.

Estimated budget: ~$0.01 - $0.02 USD.
"""
from __future__ import annotations

import json
import warnings
from typing import Any, Dict

from google.genai import types

from _budget import (
    OUTPUTS_DIR,
    assert_budget_available,
    compute_text_cost_usd,
    extract_usage_dict,
    get_cumulative_usd,
    make_client,
    record_entry,
)


def _run_thinking_probe(
    client: Any,
    model: str,
    thinking_level: str,
    prompt: str,
    label: str,
    max_output_tokens: int = 1024,
) -> Dict[str, Any]:
    """Executes one small thinking call, capturing SDK warnings, tokens, and USD."""
    assert_budget_available(0.02, label)
    captured_warnings = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        thinking_cfg = types.ThinkingConfig(
            thinking_level=thinking_level,
            include_thoughts=True,
        )
        captured_warnings = [f"{w.category.__name__}: {w.message}" for w in caught]

    config = types.GenerateContentConfig(
        thinking_config=thinking_cfg,
        max_output_tokens=max_output_tokens,
        temperature=0.2,
    )
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=config,
    )
    usage = extract_usage_dict(response.usage_metadata)
    cost_usd = compute_text_cost_usd(
        model=model,
        prompt_tokens=usage["prompt_token_count"],
        candidates_tokens=usage["candidates_token_count"],
        thoughts_tokens=usage["thoughts_token_count"],
        total_tokens=usage["total_token_count"],
    )

    thought_parts = []
    answer_parts = []
    if response.candidates and response.candidates[0].content:
        for part in response.candidates[0].content.parts or []:
            if getattr(part, "thought", False):
                thought_parts.append(part.text or "")
            elif getattr(part, "text", None):
                answer_parts.append(part.text)

    entry = {
        "label": label,
        "model": model,
        "requested_thinking_level": thinking_level,
        "sdk_serialized_level": str(thinking_cfg.thinking_level),
        "sdk_warnings": captured_warnings,
        "usage": usage,
        "has_thought_parts": len(thought_parts) > 0,
        "thought_preview": (thought_parts[0][:140] if thought_parts else ""),
        "answer_text": "".join(answer_parts).strip(),
        "cost_usd": round(cost_usd, 6),
    }
    record_entry("exp1_thinking", label, model, cost_usd, entry)
    return entry


def main() -> None:
    """Runs Experiment 1 probes and saves results JSON."""
    client = make_client()
    results: Dict[str, Any] = {
        "sdk_thinking_level_enum": [item.value for item in types.ThinkingLevel],
        "probes": [],
    }

    # Probe 1: gemini-4-neon with thinking_level="xhigh" via SDK ThinkingConfig
    neon_prompt = (
        "A 6-panel whiteboard explainer has 42 seconds of narration. "
        "Each panel needs equal drawing time plus 1.5s hold. "
        "Compute the exact drawing seconds per panel and return ONLY a 1-line JSON: "
        '{"draw_sec": <number>, "hold_sec": 1.5}.'
    )
    try:
        res_neon = _run_thinking_probe(
            client=client,
            model="gemini-4-neon",
            thinking_level="xhigh",
            prompt=neon_prompt,
            label="neon_xhigh_sdk_string",
            max_output_tokens=1536,
        )
        results["probes"].append({"status": "ok", **res_neon})
    except Exception as exc:  # pylint: disable=broad-exception-caught
        results["probes"].append({
            "status": "error",
            "label": "neon_xhigh_sdk_string",
            "model": "gemini-4-neon",
            "error": f"{type(exc).__name__}: {exc}",
        })

    # Probe 2: gemini-4-helium with thinking_level="medium"
    helium_prompt = (
        "List exactly 3 coarse visual drawing groups for a whiteboard scene showing "
        "Tipu Sultan standing before Srirangapatna Fort with a Mysore rocket. "
        "Return ONLY a compact JSON list of 3 short strings."
    )
    try:
        res_helium = _run_thinking_probe(
            client=client,
            model="gemini-4-helium",
            thinking_level="medium",
            prompt=helium_prompt,
            label="helium_medium_sdk_string",
            max_output_tokens=1024,
        )
        results["probes"].append({"status": "ok", **res_helium})
    except Exception as exc:  # pylint: disable=broad-exception-caught
        results["probes"].append({
            "status": "error",
            "label": "helium_medium_sdk_string",
            "model": "gemini-4-helium",
            "error": f"{type(exc).__name__}: {exc}",
        })

    results["cumulative_usd"] = get_cumulative_usd()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / "exp1_thinking_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
