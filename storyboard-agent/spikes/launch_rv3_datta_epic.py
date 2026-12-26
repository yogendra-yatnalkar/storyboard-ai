"""Thin UTF-8 CLI launcher for Stage-B 5-min Marathi Datta Dev Origin epic.

Invokes the REAL ``storyboard-agent/main.py create`` ADK 2.11 CLI harness cleanly
with lossless UTF-8 Devanagari argv on Windows, verifies Turn-1 HITL plan resolution
(``Target Language: marathi`` & 6 scenes), approves via stdin (``approve``), and logs
full stdout/stderr to ``spikes/outputs/rv3_datta_qa/datta_epic_run.log``.
"""

from __future__ import annotations

import datetime
import os
import subprocess
import sys
from pathlib import Path
from typing import List

SPIKES_DIR = Path(__file__).resolve().parent
AGENT_ROOT = SPIKES_DIR.parent
REPO_ROOT = AGENT_ROOT.parent
QA_DIR = SPIKES_DIR / "outputs" / "rv3_datta_qa"
LOG_PATH = QA_DIR / "datta_epic_run.log"

DATTA_MARATHI_TOPIC = (
    "श्री दत्तात्रेयांचा अवतार आणि दत्त देव उत्पत्तीची संपूर्ण कथा मराठीमध्ये सांगा. "
    "6 भागांमध्ये (Parts): "
    "(1) अत्रि ऋषी आणि सती अनसूया यांचे तपोवन व पातिव्रत्य, "
    "(2) नारदमुनी आणि लक्ष्मी-सरस्वती-पार्वती यांचा मत्सर, "
    "(3) अतिथी रूपात ब्रह्मा-विष्णू-महेश यांची कठीण परीक्षा, "
    "(4) सती अनसूयेच्या पातिव्रत्याचा चमत्कार आणि त्रिदेवांचे तीन तेजस्वी बाळांमध्ये रूपांतर, "
    "(5) त्रिदेवींची क्षमायाचना आणि त्रिदेवांचे मूळ रूप, "
    "(6) अत्रि-अनसूया यांना महावरदान आणि तीन मुखे व सहा भुजा असलेल्या "
    "श्री दत्तात्रेयांचा पवित्र अवतार व वारसा."
)


def main() -> int:
    """Launch real ``storyboard-agent/main.py create`` and auto-approve Turn-1 via stdin."""
    QA_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    run_dir = REPO_ROOT / "output" / f"{stamp}-rv3-datta-dev-origin-marathi"
    run_dir.mkdir(parents=True, exist_ok=True)
    (QA_DIR / "latest_run_dir.txt").write_text(str(run_dir), encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["STORYBOARD_MAX_RUN_USD"] = "6.50"
    env["STORYBOARD_ENFORCE_HARD_CAP"] = "true"
    env["STORYBOARD_WARN_AT_USD"] = "5.00"
    env["MAX_PARTS"] = "6"

    cmd: List[str] = [
        sys.executable,
        "-u",
        str(AGENT_ROOT / "main.py"),
        "create",
        DATTA_MARATHI_TOPIC,
        "--parts",
        "6",
        "--output-dir",
        str(run_dir),
    ]

    print(f"[Launcher] Starting real main.py create -> {run_dir}", flush=True)
    print(f"[Launcher] Full UTF-8 log -> {LOG_PATH}", flush=True)

    captured_turn1: List[str] = []
    approved_sent = False

    with LOG_PATH.open("w", encoding="utf-8", buffering=1) as log_fp:
        log_fp.write(f"[Launcher] CMD: {cmd}\n")
        log_fp.write(f"[Launcher] OUTPUT_DIR: {run_dir}\n")
        with subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        ) as proc:
            assert proc.stdout is not None
            assert proc.stdin is not None
            for line in proc.stdout:
                log_fp.write(line)
                log_fp.flush()
                if not approved_sent:
                    captured_turn1.append(line)
                # Mirror key progress lines safely to console (ASCII-safe fallback if needed)
                try:
                    print(line, end="", flush=True)
                except UnicodeEncodeError:
                    print(line.encode("ascii", "replace").decode("ascii"), end="", flush=True)

                if not approved_sent and "[HITL Gate]:" in line:
                    turn1_blob = "".join(captured_turn1)
                    has_marathi = "Target Language: marathi" in turn1_blob
                    has_6_scenes = "Total Scenes:    6" in turn1_blob
                    status_msg = (
                        f"[Launcher] Turn-1 HITL detected "
                        f"(marathi={has_marathi}, scenes_6={has_6_scenes}). "
                    )
                    if not has_marathi or not has_6_scenes:
                        abort_msg = status_msg + "ABORTING via stdin 'cancel' before render!\n"
                        log_fp.write(abort_msg)
                        print(abort_msg, flush=True)
                        proc.stdin.write("cancel\n")
                        proc.stdin.flush()
                        approved_sent = True
                    else:
                        ok_msg = status_msg + "Approving via stdin 'approve'...\n"
                        log_fp.write(ok_msg)
                        print(ok_msg, flush=True)
                        proc.stdin.write("approve\n")
                        proc.stdin.flush()
                        approved_sent = True

            exit_code = proc.wait()
            footer = f"\n[Launcher] main.py create exited with code {exit_code}\n"
            log_fp.write(footer)
            print(footer, flush=True)
            return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
