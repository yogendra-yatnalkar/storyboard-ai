"""
Documented Local Antigravity (`ConversationService`) Bridge for Storyboard AI Web Studio.

Auto-detects whether a local Antigravity language server is reachable via the documented
`ANTIGRAVITY_LS_ADDRESS` and `ANTIGRAVITY_CSRF_TOKEN` environment variables using the
Connect HTTP+JSON `product.v1.ConversationService` endpoints (`ListConversations`,
`CreateConversation`, `GetConversation`).

Security invariant:
- NEVER logs, prints, raises, or returns `ANTIGRAVITY_CSRF_TOKEN` or `GEMINI_API_KEY`.
- NEVER reads or modifies `~/.gemini/config/config.json`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONNECT_SERVICE_PREFIX = "/product.v1.ConversationService"
DEFAULT_PLUGIN_NAME = "storyboard-studio"


class AgyBridgeError(RuntimeError):
    """Raised when a documented Antigravity ConversationService call fails safely."""


def _redact_secret(text: str, secrets: List[str]) -> str:
    """Strips any secret values from an error string before returning or logging."""
    cleaned = str(text or "")
    for secret in secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _get_env_credentials(env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Reads Antigravity local language-server environment variables without mutating state."""
    source = os.environ if env is None else env
    address = (source.get("ANTIGRAVITY_LS_ADDRESS") or "").strip()
    if address.startswith("http://"):
        address = address[len("http://"):]
    elif address.startswith("https://"):
        address = address[len("https://"):]
    address = address.rstrip("/")
    csrf_token = (source.get("ANTIGRAVITY_CSRF_TOKEN") or "").strip()
    project_id = (source.get("ANTIGRAVITY_PROJECT_ID") or "").strip()
    return {
        "address": address,
        "csrf_token": csrf_token,
        "project_id": project_id,
    }


def _build_connect_headers(csrf_token: str) -> Dict[str, str]:
    """Builds exact documented Connect HTTP+JSON headers for `ConversationService`."""
    return {
        "Content-Type": "application/json",
        "Connect-Protocol-Version": "1",
        "x-antigravity-csrf-token": csrf_token,
    }


def _read_plugin_version(manifest_path: Path) -> Optional[str]:
    """Reads only the version string from a plugin.json file safely."""
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        version = data.get("version")
        return str(version) if version else None
    except (OSError, ValueError, TypeError):
        return None


def is_storyboard_plugin_installed(
    plugin_name: str = DEFAULT_PLUGIN_NAME,
    *,
    home_dir: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Checks whether `storyboard-studio` is installed globally (`~/.gemini/config/plugins/`)
    or registered in the current workspace (`plugins/` + `.agents/plugins.json`).
    Never reads or modifies `~/.gemini/config/config.json`.
    """
    resolved_home = Path(home_dir) if home_dir is not None else Path.home()
    resolved_root = Path(project_root) if project_root is not None else PROJECT_ROOT

    global_manifest = resolved_home / ".gemini" / "config" / "plugins" / plugin_name / "plugin.json"
    workspace_manifest = resolved_root / "plugins" / plugin_name / "plugin.json"
    workspace_registry = resolved_root / ".agents" / "plugins.json"

    global_installed = global_manifest.is_file()
    workspace_installed = workspace_manifest.is_file() and workspace_registry.is_file()
    plugin_version = _read_plugin_version(global_manifest) or _read_plugin_version(workspace_manifest)

    return {
        "installed": bool(global_installed or workspace_installed),
        "global_installed": global_installed,
        "workspace_installed": workspace_installed,
        "plugin_version": plugin_version,
    }


def detect_agy_harness(
    timeout_sec: float = 1.5,
    *,
    env: Optional[Mapping[str, str]] = None,
    home_dir: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Detects whether a local Antigravity `ConversationService` is running and reachable.
    Calls documented `POST http://{ANTIGRAVITY_LS_ADDRESS}/product.v1.ConversationService/ListConversations`
    with `{"pageSize": 1}`. Never leaks `ANTIGRAVITY_CSRF_TOKEN` or `GEMINI_API_KEY`.
    """
    creds = _get_env_credentials(env)
    plugin_info = is_storyboard_plugin_installed(home_dir=home_dir, project_root=project_root)
    source_env = os.environ if env is None else env
    secret_list = [creds["csrf_token"], source_env.get("GEMINI_API_KEY", "")]

    base_result: Dict[str, Any] = {
        "available": False,
        "reason": "",
        "plugin_installed": plugin_info["installed"],
        "global_plugin_installed": plugin_info["global_installed"],
        "workspace_plugin_installed": plugin_info["workspace_installed"],
        "plugin_version": plugin_info["plugin_version"],
        "has_project_id": bool(creds["project_id"]),
    }

    if not creds["address"] or not creds["csrf_token"]:
        base_result["reason"] = "Antigravity local server environment is not active."
        return base_result

    url = f"http://{creds['address']}{CONNECT_SERVICE_PREFIX}/ListConversations"
    try:
        resp = requests.post(
            url,
            headers=_build_connect_headers(creds["csrf_token"]),
            json={"pageSize": 1},
            timeout=timeout_sec,
        )
    except requests.RequestException as exc:
        base_result["reason"] = _redact_secret(
            f"Antigravity ConversationService unreachable: {type(exc).__name__}",
            secret_list,
        )
        return base_result

    if resp.status_code != 200:
        base_result["reason"] = f"Antigravity ConversationService returned HTTP {resp.status_code}."
        return base_result

    try:
        payload = resp.json()
    except ValueError:
        base_result["reason"] = "Antigravity ConversationService returned non-JSON response."
        return base_result

    if not isinstance(payload, dict):
        base_result["reason"] = "Unexpected Antigravity ConversationService response format."
        return base_result

    base_result["available"] = True
    base_result["reason"] = "Antigravity ConversationService reachable."
    return base_result


def build_agy_production_prompt(
    *,
    topic: str,
    output_dir: str,
    verbatim_mode: bool = False,
    requested_parts: Optional[int] = None,
    input_folder: Optional[str] = None,
    uploaded_files: Optional[List[str]] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> str:
    """Builds a structured Antigravity `storyboard-studio` prompt with mandatory HITL gate."""
    lines: List[str] = [
        "Produce a Storyboard AI Studio video using the `storyboard-studio` plugin "
        "(`storyboard-director`, `storyboard-scene-producer`, `storyboard-liveliness-coder`, "
        "and `storyboard-music-composer` skills) via the local `storyboard_studio_tools` MCP server "
        "($0.00 LLM spend).",
        "",
        f"Topic / Instructions: {topic.strip()}",
        f"Run Output Directory: {output_dir}",
        f"Narration Mode: {'STRICT VERBATIM (script_editable=false)' if verbatim_mode else 'Creative Documentary'}",
    ]
    if requested_parts:
        lines.append(f"Requested Chapters/Parts: {int(requested_parts)}")
    if input_folder:
        lines.append(f"Local Asset Folder: {input_folder}")
    if uploaded_files:
        lines.append("Uploaded Local Files:")
        for fpath in uploaded_files:
            lines.append(f"  - {fpath}")
    if config_overrides:
        lines.append(f"Creator Config Overrides: {json.dumps(config_overrides, sort_keys=True)}")

    lines.extend([
        "",
        "Mandatory Storyboard Studio Guardrails:",
        "1. STRICT HITL CONFIRMATION: Present the full chapter outline, zero-jargon analogies, "
        "Color Bible, local vs. web asset plan, target duration, and upfront USD cost estimate "
        "for explicit human approval BEFORE calling any paid media tool — unless the prompt "
        "explicitly states 'skip plan confirmation'.",
        "2. Keep all LLM reasoning, vision QA, SAM group authoring, `window.SB.*` motion coding, "
        "and `$0.00` organic procedural music composition native inside Antigravity ($0.00 LLM).",
        "3. Save all artifacts cleanly inside the Run Output Directory above so the Web Studio "
        "History & Cost Breakdown views can inspect them live.",
    ])
    return "\n".join(lines)


def _parse_conversation_summary(conv: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts safe public metadata and run state from a ConversationService response object."""
    conv_id = str(conv.get("id") or "")
    annotations = conv.get("annotations") if isinstance(conv.get("annotations"), dict) else {}
    metadata = conv.get("metadata") if isinstance(conv.get("metadata"), dict) else {}
    state = conv.get("state") if isinstance(conv.get("state"), dict) else {}

    title = str(annotations.get("title") or state.get("summary") or "")
    tags = metadata.get("tags") or annotations.get("tags") or []
    run_state = str(state.get("runState") or "RUN_STATE_UNSPECIFIED")
    summary = str(state.get("summary") or "")
    update_time = str(state.get("updateTime") or "")

    return {
        "conversation_id": conv_id,
        "title": title,
        "run_state": run_state,
        "summary": summary,
        "update_time": update_time,
        "tags": list(tags) if isinstance(tags, list) else [],
        "conversation_link": f"conversation://{conv_id}" if conv_id else None,
    }


def launch_agy_conversation(
    *,
    topic: str,
    output_dir: str,
    title: Optional[str] = None,
    verbatim_mode: bool = False,
    requested_parts: Optional[int] = None,
    input_folder: Optional[str] = None,
    uploaded_files: Optional[List[str]] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
    model: str = "pro",
    timeout_sec: float = 10.0,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """
    Launches a new local Antigravity conversation via documented `CreateConversation`.
    Includes `projectId` when `ANTIGRAVITY_PROJECT_ID` is set, tags `["storyboard-studio", "web-ui"]`,
    and the structured prompt including uploaded/folder assets and mandatory HITL gate.
    """
    creds = _get_env_credentials(env)
    source_env = os.environ if env is None else env
    secret_list = [creds["csrf_token"], source_env.get("GEMINI_API_KEY", "")]

    if not creds["address"] or not creds["csrf_token"]:
        raise AgyBridgeError("Antigravity local server environment is not active.")

    clean_title = (title or f"Storyboard Studio: {topic.strip()[:72]}").strip()
    prompt_text = build_agy_production_prompt(
        topic=topic,
        output_dir=output_dir,
        verbatim_mode=verbatim_mode,
        requested_parts=requested_parts,
        input_folder=input_folder,
        uploaded_files=uploaded_files,
        config_overrides=config_overrides,
    )

    body: Dict[str, Any] = {
        "title": clean_title,
        "model": model,
        "tags": ["storyboard-studio", "web-ui"],
        "prompt": [{"text": prompt_text}],
    }
    if creds["project_id"]:
        body["projectId"] = creds["project_id"]

    url = f"http://{creds['address']}{CONNECT_SERVICE_PREFIX}/CreateConversation"
    try:
        resp = requests.post(
            url,
            headers=_build_connect_headers(creds["csrf_token"]),
            json=body,
            timeout=timeout_sec,
        )
    except requests.RequestException as exc:
        raise AgyBridgeError(
            _redact_secret(f"Failed to connect to Antigravity CreateConversation: {exc}", secret_list)
        ) from exc

    if resp.status_code != 200:
        raise AgyBridgeError(
            _redact_secret(
                f"Antigravity CreateConversation failed with HTTP {resp.status_code}.",
                secret_list,
            )
        )

    try:
        data = resp.json()
    except ValueError as exc:
        raise AgyBridgeError("Antigravity CreateConversation returned invalid JSON.") from exc

    conv = data.get("conversation") if isinstance(data, dict) else None
    if not isinstance(conv, dict) or not conv.get("id"):
        raise AgyBridgeError("Antigravity CreateConversation did not return a conversation ID.")

    parsed = _parse_conversation_summary(conv)
    if not parsed["title"]:
        parsed["title"] = clean_title
    return parsed


def get_agy_conversation_state(
    conversation_id: str,
    *,
    timeout_sec: float = 5.0,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Polls an Antigravity conversation's run state via documented `GetConversation`."""
    if not conversation_id or not isinstance(conversation_id, str):
        raise AgyBridgeError("conversation_id must be a non-empty string.")

    creds = _get_env_credentials(env)
    source_env = os.environ if env is None else env
    secret_list = [creds["csrf_token"], source_env.get("GEMINI_API_KEY", "")]

    if not creds["address"] or not creds["csrf_token"]:
        raise AgyBridgeError("Antigravity local server environment is not active.")

    url = f"http://{creds['address']}{CONNECT_SERVICE_PREFIX}/GetConversation"
    try:
        resp = requests.post(
            url,
            headers=_build_connect_headers(creds["csrf_token"]),
            json={"conversationId": conversation_id},
            timeout=timeout_sec,
        )
    except requests.RequestException as exc:
        raise AgyBridgeError(
            _redact_secret(f"Failed to poll Antigravity GetConversation: {exc}", secret_list)
        ) from exc

    if resp.status_code != 200:
        raise AgyBridgeError(
            _redact_secret(
                f"Antigravity GetConversation failed with HTTP {resp.status_code}.",
                secret_list,
            )
        )

    try:
        data = resp.json()
    except ValueError as exc:
        raise AgyBridgeError("Antigravity GetConversation returned invalid JSON.") from exc

    if not isinstance(data, dict):
        raise AgyBridgeError("Antigravity GetConversation returned unexpected payload.")

    conv = data.get("conversation") if isinstance(data.get("conversation"), dict) else data
    parsed = _parse_conversation_summary(conv)
    if not parsed["conversation_id"]:
        parsed["conversation_id"] = conversation_id
        parsed["conversation_link"] = f"conversation://{conversation_id}"
    return parsed
