"""Experiment 3: Live Video Model Availability + 360p->720p Whiteboard Upsampling Visual Test.

Tests:
1. Checks live which video models (veo-* vs gemini-omni-1.2-flash / gemini-omni-1.1-flash)
   are actually callable on this Google AI Studio API key ($0.00 metadata checks).
2. Generates ONE short (5s) 360p 16:9 image-to-video clip from a sliced panel of Experiment 2
   using gemini-omni-1.2-flash via client.interactions.create.
3. Runs a local FFmpeg whiteboard upsampler (scale=1280:720:flags=lanczos + unsharp + clean
   white floor), extracts 2 keyframes from both raw 360p and upsampled 720p clips as PNGs
   for direct visual inspection.

Estimated budget: ~$0.10 - $0.18 USD.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import httpx

from _budget import (
    MODEL_PRICING,
    OUTPUTS_DIR,
    assert_budget_available,
    get_cumulative_usd,
    load_api_key,
    make_client,
    record_entry,
)

VEO_CANDIDATES = [
    "veo-3.1-lite-generate-preview",
    "veo-3.1-generate-preview",
    "veo-3.0-generate-001",
    "veo-2.0-generate-001",
]
OMNI_CANDIDATES = [
    "gemini-omni-1.2-flash",
    "gemini-omni-1.1-flash",
    "gemini-omni-flash-preview",
]


def _probe_video_models() -> Dict[str, Any]:
    """Checks free model listing and models.get availability across v1beta, v1alpha, v1."""
    availability: Dict[str, Any] = {
        "veo_models_in_list": {},
        "omni_models_in_list": {},
        "direct_get_v1beta": {},
    }
    for ver in ("v1beta", "v1alpha", "v1"):
        client = make_client(api_version=ver, timeout_ms=30_000)
        names = [m.name for m in client.models.list()]
        availability["veo_models_in_list"][ver] = [n for n in names if "veo" in n.lower()]
        availability["omni_models_in_list"][ver] = [n for n in names if "omni" in n.lower()]

    v1beta_client = make_client(api_version="v1beta", timeout_ms=30_000)
    for model_id in VEO_CANDIDATES + OMNI_CANDIDATES:
        try:
            info = v1beta_client.models.get(model=model_id)
            availability["direct_get_v1beta"][model_id] = {
                "available": True,
                "supported_actions": list(info.supported_actions or []),
                "input_token_limit": info.input_token_limit,
                "output_token_limit": info.output_token_limit,
            }
        except Exception as exc:  # pylint: disable=broad-exception-caught
            availability["direct_get_v1beta"][model_id] = {
                "available": False,
                "error": f"{type(exc).__name__}: {str(exc)[:180]}",
            }
    return availability


def _extract_video_bytes(interaction: Any, api_key: str) -> bytes:
    """Extracts MP4 video bytes from Interaction.output_video or steps (inline or URI)."""
    video_obj = getattr(interaction, "output_video", None)
    if video_obj is None and getattr(interaction, "steps", None):
        for step in interaction.steps:
            for block in getattr(step, "content", None) or []:
                if getattr(block, "type", None) == "video":
                    video_obj = block
                    break
    if video_obj is None:
        raise RuntimeError(
            f"Interaction finished (status={getattr(interaction, 'status', None)}) "
            f"with no output_video. Errors={getattr(interaction, 'errors', None)}"
        )
    data = getattr(video_obj, "data", None)
    if data:
        return base64.b64decode(data) if isinstance(data, str) else bytes(data)
    uri = getattr(video_obj, "uri", None)
    if uri:
        headers = {"x-goog-api-key": api_key}
        with httpx.Client(timeout=120.0, follow_redirects=True) as http_client:
            resp = http_client.get(uri, headers=headers)
            resp.raise_for_status()
            return resp.content
    raise RuntimeError("output_video contained neither inline data nor a downloadable URI.")


def _compute_omni_cost(usage_obj: Any, duration_sec: float) -> Dict[str, Any]:
    """Computes exact token-based USD for gemini-omni-1.2-flash from Interaction.usage."""
    rates = MODEL_PRICING["gemini-omni-1.2-flash"]
    if usage_obj is None:
        fallback = duration_sec * rates["fallback_360p_per_sec"]
        return {"usage_raw": None, "method": "fallback_per_sec", "cost_usd": round(fallback, 6)}

    usage_dict = usage_obj.model_dump(exclude_none=True) if hasattr(usage_obj, "model_dump") else {}
    in_tok = int(getattr(usage_obj, "total_input_tokens", 0) or 0)
    out_tok = int(getattr(usage_obj, "total_output_tokens", 0) or 0)
    thought_tok = int(getattr(usage_obj, "total_thought_tokens", 0) or 0)

    video_out_tok = 0
    non_video_out_tok = 0
    for item in getattr(usage_obj, "output_tokens_by_modality", None) or []:
        mod = str(getattr(item, "modality", "")).lower()
        toks = int(getattr(item, "tokens", 0) or 0)
        if "video" in mod:
            video_out_tok += toks
        else:
            non_video_out_tok += toks

    if video_out_tok == 0 and out_tok > 0:
        video_out_tok = out_tok

    token_cost = (
        (in_tok / 1_000_000.0) * rates["input_per_1m"]
        + ((non_video_out_tok + thought_tok) / 1_000_000.0) * rates["output_per_1m"]
        + (video_out_tok / 1_000_000.0) * rates["video_output_per_1m"]
    )
    fallback_cost = duration_sec * rates["fallback_360p_per_sec"]
    # Use exact token billing when non-zero; keep fallback logged for transparency.
    final_cost = token_cost if token_cost > 0 else fallback_cost
    return {
        "usage_raw": usage_dict,
        "input_tokens": in_tok,
        "video_output_tokens": video_out_tok,
        "non_video_output_tokens": non_video_out_tok,
        "thought_tokens": thought_tok,
        "token_cost_usd": round(token_cost, 6),
        "fallback_per_sec_usd": round(fallback_cost, 6),
        "cost_usd": round(final_cost, 6),
    }


def _ffprobe_info(video_path: Path) -> Dict[str, Any]:
    """Returns resolution, fps, duration, and audio stream info using ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {"error": "ffprobe not found"}
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {
        "width": v_stream.get("width"),
        "height": v_stream.get("height"),
        "r_frame_rate": v_stream.get("r_frame_rate"),
        "duration": float(data.get("format", {}).get("duration", 0.0) or 0.0),
        "size_bytes": int(data.get("format", {}).get("size", 0) or 0),
        "has_audio": a_stream is not None,
    }


def _upsample_whiteboard_720p(raw_360p_path: Path, out_720p_path: Path) -> None:
    """Upsamples 360p whiteboard video to 720p with lanczos + unsharp + clean white floor."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found on PATH.")
    # Lanczos 1280x720 + crisp edge unsharp + gentle whiteboard white-floor lift (near-white -> pure white)
    vf_chain = (
        "scale=1280:720:flags=lanczos,"
        "unsharp=5:5:1.15:5:5:0.0,"
        "curves=all='0/0 0.15/0.11 0.88/0.94 0.94/1 1/1'"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(raw_360p_path),
        "-vf",
        vf_chain,
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        str(out_720p_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _extract_keyframes(video_path: Path, prefix: str, timestamps: List[float]) -> List[str]:
    """Extracts PNG keyframes at specified timestamps via FFmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found on PATH.")
    extracted: List[str] = []
    for idx, timestamp_sec in enumerate(timestamps, start=1):
        out_png = OUTPUTS_DIR / f"{prefix}_kf{idx}_{timestamp_sec:.1f}s.png"
        cmd = [
            ffmpeg,
            "-y",
            "-ss",
            f"{timestamp_sec:.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            str(out_png),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        extracted.append(str(out_png))
    return extracted


def main() -> None:
    """Runs Experiment 3 live video probe, 5s 360p generation, and 720p upsampling."""
    parser = argparse.ArgumentParser(description="Experiment 3: Video model & 360p->720p test.")
    parser.add_argument(
        "--panel",
        default=str(OUTPUTS_DIR / "exp2_panel_4.png"),
        help="Path to sliced Experiment 2 panel image to animate.",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=5,
        help="Clip duration in seconds (default 5s to keep cost <= $0.18).",
    )
    args = parser.parse_args()

    panel_path = Path(args.panel)
    if not panel_path.exists():
        raise FileNotFoundError(f"Input panel not found: {panel_path}")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    availability = _probe_video_models()

    # Check conservative budget headroom before calling gemini-omni-1.2-flash
    assert_budget_available(0.20, "exp3_omni_1_2_flash_360p_5s")
    api_key = load_api_key()
    client = make_client(api_version="v1beta", timeout_ms=300_000)

    img_b64 = base64.b64encode(panel_path.read_bytes()).decode("ascii")
    motion_prompt = (
        "Bring this exact minimalist whiteboard marker illustration gently to life for 5 seconds. "
        "Maintain the EXACT pure white #FFFFFF background, crisp black ink outlines, and "
        "selective crimson-and-gold accents throughout every frame. "
        "Animate smooth subtle 2D motion of the scene elements (rockets gliding along their "
        "crimson arcs with gentle trailing sparks and slight camera pan). "
        "Strictly NO hands, NO pens, NO dark backgrounds, NO photorealistic shift."
    )

    interaction = client.interactions.create(
        model="gemini-omni-1.2-flash",
        input=[
            {"type": "image", "data": img_b64, "mime_type": "image/png"},
            {"type": "text", "text": motion_prompt},
        ],
        generation_config={"video_config": {"task": "image_to_video"}},
        response_format={
            "type": "video",
            "duration": f"{args.duration}s",
            "resolution": "360p",
            "aspect_ratio": "16:9",
            "delivery": "inline",
        },
        timeout=300.0,
    )

    raw_mp4 = OUTPUTS_DIR / "exp3_omni_360p_raw.mp4"
    video_bytes = _extract_video_bytes(interaction, api_key)
    raw_mp4.write_bytes(video_bytes)

    raw_info = _ffprobe_info(raw_mp4)
    actual_dur = float(raw_info.get("duration") or args.duration)
    cost_info = _compute_omni_cost(getattr(interaction, "usage", None), actual_dur)

    record_entry(
        "exp3_video_compare",
        "omni_1_2_flash_360p_i2v",
        "gemini-omni-1.2-flash",
        cost_info["cost_usd"],
        {
            "interaction_id": getattr(interaction, "id", None),
            "status": str(getattr(interaction, "status", None)),
            "panel_used": str(panel_path),
            "raw_probe": raw_info,
            "cost_breakdown": cost_info,
        },
    )

    upsampled_mp4 = OUTPUTS_DIR / "exp3_omni_720p_upsampled.mp4"
    _upsample_whiteboard_720p(raw_mp4, upsampled_mp4)
    up_info = _ffprobe_info(upsampled_mp4)

    kf_times = [min(1.0, actual_dur * 0.25), min(3.5, actual_dur * 0.75)]
    raw_kfs = _extract_keyframes(raw_mp4, "exp3_raw360p", kf_times)
    up_kfs = _extract_keyframes(upsampled_mp4, "exp3_up720p", kf_times)

    summary = {
        "model_availability": availability,
        "panel_used": str(panel_path),
        "raw_360p_mp4": str(raw_mp4),
        "raw_360p_probe": raw_info,
        "upsampled_720p_mp4": str(upsampled_mp4),
        "upsampled_720p_probe": up_info,
        "raw_keyframes": raw_kfs,
        "upsampled_keyframes": up_kfs,
        "cost_breakdown": cost_info,
        "cumulative_usd": get_cumulative_usd(),
    }
    (OUTPUTS_DIR / "exp3_video_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
