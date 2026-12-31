"""Thin UTF-8 CLI launcher for RV4 Phase-2 10-Chapter Currency Documentary.

Invokes the REAL ``storyboard-agent/main.py create`` ADK 2.11 harness with lossless
Unicode argv (preserving ``₹94``, ``≈``, ``&``, ``->`` on Windows) and strict
``<= $4.95`` hard budget guardrails.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import List

SPIKES_DIR = Path(__file__).resolve().parent
AGENT_ROOT = SPIKES_DIR.parent
REPO_ROOT = AGENT_ROOT.parent
CONFIG_YAML = REPO_ROOT / "output" / "rv4-phase2-currency-config.yaml"
OUTPUT_DIR = REPO_ROOT / "output" / "rv4-phase2-currency-exchange-rates-en"
LOG_PATH = SPIKES_DIR / "outputs" / "rv4_phase2_qa" / "phase2_currency_run.log"

PHASE2_PROMPT = (
    "Create a thorough, publication-grade 10-to-14-minute English whiteboard documentary titled "
    "'How Currency Exchange Rates Are Decided: Inside the USD to INR Rate' structured into exactly "
    "10 rich chapters (40 full-bleed 16:9 panels total). Write deeply informative, conversational, "
    "human-sounding documentary narration of 42-50 words per panel (170-200 words per chapter, "
    "~1,750-1,950 words total so the finished documentary runs 11 to 13.5 minutes). Cover the "
    "complete end-to-end story using USD vs INR (~94 INR per $1 USD) as the anchor example across "
    "these 10 chapters: "
    "(1) The ₹94 Question & Inside the $9.6 Trillion Daily Global FX Arena (cinematic trading floor "
    "opening, why no single person sets the price), "
    "(2) From Gold & Bretton Woods 1944 to the 1971 Nixon Shock, India's 1991 Liberalization & "
    "Fixed vs Managed vs Free Float regimes, "
    "(3) Who Actually Decides the Rate Every Millisecond — Global Interbank FX Network, Market "
    "Makers, Bid-Ask Spreads & Real Order Flow, "
    "(4) Supply & Demand Mechanics — Exports, Crude Oil & Electronics Imports, Remittances & "
    "Current Account Balance, "
    "(5) Inflation & Purchasing Power Parity (PPP) — Why Cumulative Inflation Explains ₹45 to ₹94 "
    "Over Time & Real Effective Exchange Rate (REER), "
    "(6) Interest Rates & Global Capital Flows — US Fed vs RBI Policy Rates, Yield Differentials, "
    "Foreign Portfolio Investors (FPIs) & Carry Trades, "
    "(7) The Central Bank's Invisible Hand — How the RBI Uses Forex Reserves to Smooth Volatility "
    "Without Fighting Long-Term Fundamentals, "
    "(8) Global Shocks, Oil Prices & the Safe-Haven US Dollar (DXY Index & Flight to Safety), "
    "(9) Complete End-to-End Lifecycle of a Real Cross-Border Transaction (Software Exporter or "
    "Tuition Wire -> Bank -> SWIFT / Nostro-Vostro -> Interbank Spot Desk -> FBIL Reference Rate "
    "-> Settled INR), "
    "(10) Winners, Losers & Why a Stronger Currency Isn't Always Better (Importers, Students, "
    "Exporters, Remittances & Big-Picture Takeaway). "
    "Mix dramatic human/world scenes (trading floor, central bank vaults, container ports, Bretton "
    "Woods hall, engineers & families) with ultra-clean visual diagrams, charts, maps, and flow "
    "schematics (strictly zero text baked into drawings; use crisp top-margin vector callouts for "
    "key figures like '$9.6 Trillion/Day', '1 USD ≈ ₹94', '1944 Bretton Woods', "
    "'1971 Floating Era', 'RBI Managed Float')."
)


def main() -> int:
    """Launch real ``storyboard-agent/main.py create`` for RV4 Phase-2."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["STORYBOARD_MAX_RUN_USD"] = "4.95"
    env["STORYBOARD_ENFORCE_HARD_CAP"] = "true"

    cmd: List[str] = [
        sys.executable,
        "-u",
        str(AGENT_ROOT / "main.py"),
        "create",
        PHASE2_PROMPT,
        "--config",
        str(CONFIG_YAML),
        "--parts",
        "10",
        "--language",
        "english",
        "--auto-approve",
        "--output-dir",
        str(OUTPUT_DIR),
    ]

    print(f"[Phase-2 Launcher] Output dir -> {OUTPUT_DIR}", flush=True)
    print(f"[Phase-2 Launcher] Config     -> {CONFIG_YAML}", flush=True)
    print(f"[Phase-2 Launcher] UTF-8 log  -> {LOG_PATH}", flush=True)

    with LOG_PATH.open("w", encoding="utf-8", buffering=1) as log_fp:
        log_fp.write(f"[Phase-2 Launcher] CMD: {cmd}\n")
        with subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                log_fp.write(line)
                log_fp.flush()
                try:
                    print(line, end="", flush=True)
                except UnicodeEncodeError:
                    print(line.encode("ascii", "replace").decode("ascii"), end="", flush=True)
            exit_code = proc.wait()
            footer = f"\n[Phase-2 Launcher] main.py create exited with code {exit_code}\n"
            log_fp.write(footer)
            print(footer, flush=True)
            return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
