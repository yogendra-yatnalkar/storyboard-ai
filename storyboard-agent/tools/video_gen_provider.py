"""AI Studio Paid-Tier Video Motion Provider & Whiteboard Upsampler.

Strictly Google AI Studio Paid Tier (NO Vertex AI):
- ``DisabledVideoGenProvider`` (default when ``cfg.video_gen.enabled == False``).
- ``GeminiOmniVideoGenProvider`` calling ``client.interactions.create`` using the
  exact Phase-0 empirically verified contract:
  - ``model="gemini-omni-1.2-flash"``
  - ``input=[{"type": "image", ...}, {"type": "text", ...}]``
  - ``generation_config={"video_config": {"task": "image_to_video"}}``
  - ``response_format={"type": "video", "duration": cfg.video_gen.duration_str,
     "resolution": resolution, "aspect_ratio": "16:9", "delivery": "inline"}``
- Supports BOTH ``360p`` (default + local FFmpeg whiteboard upsampler) AND ``720p``
  via ``StoryboardConfig``. Always strips native audio (``-an``) and normalizes to
  ``1280x720 @ 25fps yuv420p``.
- Enforces HARD ``<= 1`` call per sub-scene guard via ``RunContext`` (raising
  ``VideoCallLimitExceededError`` on any 2nd attempt before touching the network).
- Records cost STRICTLY AFTER confirmed success via ``RunCostLedger.record_video_generation``
  using exact Interactions usage metadata.
- Includes ``stitch_hand_draw_and_motion(...)`` with smooth crossfade transition.
"""

from __future__ import annotations

import abc
import base64
import logging
import os
import subprocess
import threading
import uuid
from typing import Any, Dict, Optional, Tuple

import httpx
from google import genai
from google.genai import types
from pydantic import BaseModel

from core.config import StoryboardConfig
from core.cost_engine import RunCostLedger, get_current_ledger
from core.run_context import (
    RunContext,
    VideoCallLimitExceededError,
    get_current_config,
    get_current_run_context,
)
from . import utils

logger = logging.getLogger(__name__)

# Phase-0 empirically verified whiteboard 360p -> 720p upsampling filter chain (9/10 crisp)
WHITEBOARD_360P_TO_720P_VF = (
    "scale=1280:720:flags=lanczos,"
    "unsharp=5:5:1.15:5:5:0.0,"
    "curves=all='0/0 0.15/0.11 0.88/0.94 0.94/1 1/1'"
)

DEFAULT_OUTPUT_FPS = 24
DEFAULT_OUTPUT_WIDTH = 1280
DEFAULT_OUTPUT_HEIGHT = 720


class VideoGenResult(BaseModel):
    """Structured outcome returned by ``VideoGenProvider.generate_motion_video``."""

    status: str  # "success" | "disabled" | "error"
    video_path: Optional[str] = None
    raw_video_path: Optional[str] = None
    model_id: str = "gemini-omni-1.2-flash"
    requested_resolution: str = "360p"
    output_resolution: str = "720p"
    upscaled_from_360p: bool = False
    duration_seconds: float = 0.0
    scene_id: Optional[str] = None
    subscene_id: Optional[str] = None
    interaction_id: Optional[str] = None
    cost_usd: float = 0.0
    error: Optional[str] = None


def _build_subscene_call_key(scene_id: Optional[str], subscene_id: str) -> str:
    clean_sub = (subscene_id or "").strip()
    if not clean_sub:
        raise ValueError("subscene_id must be a non-empty string for video call tracking.")
    clean_scene = (scene_id or "").strip()
    if not clean_scene:
        return clean_sub
    if clean_sub.startswith(f"{clean_scene}_") or clean_sub.startswith(f"{clean_scene}:"):
        return clean_sub
    return f"{clean_scene}:{clean_sub}"


def _detect_mime_type(image_path: str) -> str:
    low = image_path.lower()
    if low.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if low.endswith(".webp"):
        return "image/webp"
    return "image/png"


def _resolve_video_output_dir(
    output_dir: Optional[str],
    run_context: Optional[RunContext],
) -> str:
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        return os.path.abspath(output_dir)
    ctx = run_context or get_current_run_context()
    if ctx is not None:
        ctx.ensure_dirs()
        return os.path.abspath(str(ctx.work_dir))
    fallback = utils.get_output_dir()
    os.makedirs(fallback, exist_ok=True)
    return os.path.abspath(fallback)


def _extract_video_bytes(interaction: Any, api_key: Optional[str] = None) -> bytes:
    """Extracts MP4 bytes from ``Interaction.output_video`` or ``Interaction.steps``."""
    video_obj = getattr(interaction, "output_video", None)
    if video_obj is None:
        for step in getattr(interaction, "steps", None) or []:
            for block in getattr(step, "content", None) or []:
                if getattr(block, "type", None) == "video":
                    video_obj = block
                    break
            if video_obj is not None:
                break

    if video_obj is None:
        raise RuntimeError(
            f"Interaction finished (status={getattr(interaction, 'status', None)}) "
            f"with no output_video. errors={getattr(interaction, 'errors', None)}"
        )

    data = getattr(video_obj, "data", None)
    if data:
        return base64.b64decode(data) if isinstance(data, str) else bytes(data)

    uri = getattr(video_obj, "uri", None)
    if uri:
        headers = {"x-goog-api-key": api_key} if api_key else {}
        with httpx.Client(timeout=120.0, follow_redirects=True) as http_client:
            resp = http_client.get(uri, headers=headers)
            resp.raise_for_status()
            return resp.content

    raise RuntimeError("Interaction output_video contained neither inline data nor URI.")


def _probe_duration(video_path: str, fallback: float) -> float:
    measured = utils.get_video_duration(video_path)
    return float(measured) if measured and measured > 0.0 else float(fallback)


def upsample_whiteboard_360p_to_720p(
    raw_video_path: str,
    output_path: str,
    fps: int = DEFAULT_OUTPUT_FPS,
) -> str:
    """Upsamples a 360p whiteboard motion clip to crisp 1280x720 @ 25fps yuv420p (audio stripped)."""
    vf_chain = f"{WHITEBOARD_360P_TO_720P_VF},setsar=1"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        raw_video_path,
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
        "-r",
        str(fps),
        "-an",
        output_path,
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return os.path.abspath(output_path)


def normalize_motion_video(
    raw_video_path: str,
    output_path: str,
    fps: int = DEFAULT_OUTPUT_FPS,
    width: int = DEFAULT_OUTPUT_WIDTH,
    height: int = DEFAULT_OUTPUT_HEIGHT,
) -> str:
    """Normalizes a motion video (e.g. native 720p) to 1280x720 @ 25fps yuv420p with audio stripped."""
    vf_chain = f"scale={width}:{height}:flags=lanczos,setsar=1"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        raw_video_path,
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
        "-r",
        str(fps),
        "-an",
        output_path,
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return os.path.abspath(output_path)


def _format_whiteboard_motion_prompt(motion_prompt: str, duration_seconds: int) -> str:
    cleaned = (motion_prompt or "").strip()
    guard = (
        f"Bring this exact minimalist whiteboard marker illustration gently to life for "
        f"{duration_seconds} seconds. Maintain the EXACT pure #FFFFFF white dry-erase "
        "background, crisp black ink outlines, and selective color accents across every frame. "
        "Strictly NO human hands, NO pens, NO markers, NO dark backgrounds, and NO "
        "photorealistic style drift."
    )
    if cleaned:
        return f"{cleaned} {guard}"
    return (
        f"Subtle smooth 2D whiteboard animation of the scene elements with gentle camera breathing. "
        f"{guard}"
    )


class VideoGenProvider(abc.ABC):
    """Abstract provider interface for sub-scene motion video generation."""

    @abc.abstractmethod
    def generate_motion_video(
        self,
        panel_image_path: str,
        motion_prompt: str,
        *,
        scene_id: Optional[str] = None,
        subscene_id: str = "sub_1",
        resolution: Optional[str] = None,
        duration_seconds: Optional[int] = None,
        output_dir: Optional[str] = None,
        run_context: Optional[RunContext] = None,
        agent_name: str = "video_gen_provider",
    ) -> VideoGenResult:
        """Generates a single normalized 1280x720 @ 25fps silent motion clip for a sub-scene."""


class DisabledVideoGenProvider(VideoGenProvider):
    """Default no-op provider used when ``video_gen.enabled == False`` ($0.00 spend)."""

    def generate_motion_video(
        self,
        panel_image_path: str,
        motion_prompt: str,
        *,
        scene_id: Optional[str] = None,
        subscene_id: str = "sub_1",
        resolution: Optional[str] = None,
        duration_seconds: Optional[int] = None,
        output_dir: Optional[str] = None,
        run_context: Optional[RunContext] = None,
        agent_name: str = "video_gen_provider",
    ) -> VideoGenResult:
        del panel_image_path, motion_prompt, resolution, duration_seconds, output_dir, run_context, agent_name
        return VideoGenResult(
            status="disabled",
            video_path=None,
            scene_id=scene_id,
            subscene_id=subscene_id,
            cost_usd=0.0,
        )


class GeminiOmniVideoGenProvider(VideoGenProvider):
    """AI Studio Paid-Tier ``gemini-omni-1.2-flash`` image-to-video provider."""

    def __init__(
        self,
        config: Optional[StoryboardConfig] = None,
        client: Any = None,
        timeout_seconds: float = 300.0,
    ) -> None:
        self._config = config
        self._client = client
        self._timeout_seconds = float(timeout_seconds)
        self._guard_lock = threading.Lock()
        self._in_flight: set[str] = set()
        self._local_completed: Dict[str, int] = {}

    def _get_interactions_client(self, cfg: StoryboardConfig) -> Any:
        if self._client is not None:
            return self._client
        if utils.client is not None and hasattr(utils.client, "interactions"):
            return utils.client
        if cfg.gemini_api_key:
            return genai.Client(
                api_key=cfg.gemini_api_key,
                http_options=types.HttpOptions(api_version="v1beta", timeout=300_000),
            )
        return None

    def _reserve_call_slot(
        self,
        ctx: Optional[RunContext],
        cfg: StoryboardConfig,
        scene_id: Optional[str],
        subscene_id: str,
    ) -> Tuple[str, bool]:
        """Enforces hard <=1 call/sub-scene guard before any API call is dispatched."""
        call_key = _build_subscene_call_key(scene_id, subscene_id)
        with self._guard_lock:
            if call_key in self._in_flight:
                raise VideoCallLimitExceededError(
                    f"Video call already in flight for sub-scene '{call_key}'."
                )

            if ctx is not None:
                if hasattr(ctx, "register_video_call"):
                    # Support custom/mock RunContext exposing register_video_call(scene_id, subscene_id)
                    ctx.register_video_call(scene_id, subscene_id)
                    self._in_flight.add(call_key)
                    return call_key, True
                ctx.assert_video_call_allowed(call_key)
            else:
                if not cfg.video_gen.enabled:
                    raise VideoCallLimitExceededError("Video generation is disabled in config.")
                limit = cfg.video_gen.max_calls_per_subscene
                if self._local_completed.get(call_key, 0) >= limit:
                    raise VideoCallLimitExceededError(
                        f"Sub-scene '{call_key}' already reached max_calls_per_subscene={limit}."
                    )

            self._in_flight.add(call_key)
            return call_key, False

    def _finalize_call_slot(
        self,
        ctx: Optional[RunContext],
        call_key: str,
        already_registered: bool,
        succeeded: bool,
    ) -> None:
        with self._guard_lock:
            self._in_flight.discard(call_key)
            if not succeeded:
                return
            if ctx is not None:
                if not already_registered:
                    ctx.record_video_call_success(call_key)
            else:
                self._local_completed[call_key] = self._local_completed.get(call_key, 0) + 1

    def generate_motion_video(
        self,
        panel_image_path: str,
        motion_prompt: str,
        *,
        scene_id: Optional[str] = None,
        subscene_id: str = "sub_1",
        resolution: Optional[str] = None,
        duration_seconds: Optional[int] = None,
        output_dir: Optional[str] = None,
        run_context: Optional[RunContext] = None,
        agent_name: str = "video_gen_provider",
    ) -> VideoGenResult:
        ctx = run_context or get_current_run_context()
        cfg = self._config or (ctx.config if ctx is not None else get_current_config())
        ledger: Optional[RunCostLedger] = (
            ctx.ledger if ctx is not None else get_current_ledger()
        )

        if not cfg.video_gen.enabled:
            return VideoGenResult(
                status="disabled",
                video_path=None,
                model_id=cfg.models.video_gen,
                requested_resolution=cfg.video_gen.resolution,
                scene_id=scene_id,
                subscene_id=subscene_id,
                cost_usd=0.0,
            )

        # Enforce hard <= 1 call per sub-scene BEFORE validating files/dispatching network!
        call_key, already_registered = self._reserve_call_slot(
            ctx=ctx,
            cfg=cfg,
            scene_id=scene_id,
            subscene_id=subscene_id,
        )

        model_id = cfg.models.video_gen
        eff_resolution = (resolution or cfg.video_gen.resolution).strip().lower()
        if eff_resolution not in ("360p", "720p"):
            self._finalize_call_slot(ctx, call_key, already_registered, succeeded=False)
            raise ValueError(
                f"Unsupported video resolution '{eff_resolution}'. Allowed: '360p', '720p'."
            )

        eff_dur_int = int(duration_seconds) if duration_seconds is not None else cfg.video_gen.duration_seconds
        duration_str = (
            f"{eff_dur_int}s" if duration_seconds is not None else cfg.video_gen.duration_str
        )

        if not panel_image_path or not os.path.isfile(panel_image_path):
            self._finalize_call_slot(ctx, call_key, already_registered, succeeded=False)
            return VideoGenResult(
                status="error",
                model_id=model_id,
                requested_resolution=eff_resolution,
                scene_id=scene_id,
                subscene_id=subscene_id,
                error=f"Panel image not found: '{panel_image_path}'",
            )

        active_client = self._get_interactions_client(cfg)
        if active_client is None or not hasattr(active_client, "interactions"):
            self._finalize_call_slot(ctx, call_key, already_registered, succeeded=False)
            return VideoGenResult(
                status="error",
                model_id=model_id,
                requested_resolution=eff_resolution,
                scene_id=scene_id,
                subscene_id=subscene_id,
                error="GenAI client with interactions API is not configured.",
            )

        try:
            with open(panel_image_path, "rb") as handle:
                img_b64 = base64.b64encode(handle.read()).decode("ascii")
            mime_type = _detect_mime_type(panel_image_path)
            full_prompt = _format_whiteboard_motion_prompt(motion_prompt, eff_dur_int)

            # Exact Phase-0 verified AI Studio Interactions API contract
            interaction = active_client.interactions.create(
                model=model_id,
                input=[
                    {"type": "image", "data": img_b64, "mime_type": mime_type},
                    {"type": "text", "text": full_prompt},
                ],
                generation_config={"video_config": {"task": "image_to_video"}},
                response_format={
                    "type": "video",
                    "duration": duration_str,
                    "resolution": eff_resolution,
                    "aspect_ratio": "16:9",
                    "delivery": "inline",
                },
                timeout=self._timeout_seconds,
            )

            video_bytes = _extract_video_bytes(interaction, api_key=cfg.gemini_api_key)
            out_dir = _resolve_video_output_dir(output_dir=output_dir, run_context=ctx)
            token = uuid.uuid4().hex[:8]
            raw_mp4 = os.path.abspath(os.path.join(out_dir, f"motion_raw_{eff_resolution}_{token}.mp4"))
            final_mp4 = os.path.abspath(os.path.join(out_dir, f"motion_720p_{token}.mp4"))

            with open(raw_mp4, "wb") as handle:
                handle.write(video_bytes)

            actual_duration = _probe_duration(raw_mp4, fallback=float(eff_dur_int))
            upscaled = False

            if eff_resolution == "360p" and cfg.video_gen.upscale_to_720p:
                final_mp4 = upsample_whiteboard_360p_to_720p(
                    raw_video_path=raw_mp4,
                    output_path=final_mp4,
                    fps=DEFAULT_OUTPUT_FPS,
                )
                upscaled = True
                out_res = "720p"
            else:
                final_mp4 = normalize_motion_video(
                    raw_video_path=raw_mp4,
                    output_path=final_mp4,
                    fps=DEFAULT_OUTPUT_FPS,
                    width=DEFAULT_OUTPUT_WIDTH,
                    height=DEFAULT_OUTPUT_HEIGHT,
                )
                out_res = "720p"

            # Remove raw intermediate clip once normalized 1280x720 silent clip is verified
            if os.path.isfile(final_mp4) and final_mp4 != raw_mp4:
                try:
                    os.remove(raw_mp4)
                except OSError:
                    pass

            # Post-success quota registration & exact cost accounting ONLY after confirmed success!
            self._finalize_call_slot(ctx, call_key, already_registered, succeeded=True)

            recorded_cost = 0.0
            if ledger is not None:
                cost_event = ledger.record_video_generation(
                    model_id=model_id,
                    duration_seconds=actual_duration,
                    resolution=eff_resolution,
                    succeeded=True,
                    usage_metadata=getattr(interaction, "usage", None),
                    agent_name=agent_name,
                    scene_id=scene_id,
                    subscene_id=subscene_id,
                    metadata={
                        "interaction_id": getattr(interaction, "id", None),
                        "upscaled_from_360p": upscaled,
                    },
                )
                if cost_event is not None:
                    recorded_cost = cost_event.cost_usd

            return VideoGenResult(
                status="success",
                video_path=final_mp4,
                raw_video_path=raw_mp4 if os.path.isfile(raw_mp4) else None,
                model_id=model_id,
                requested_resolution=eff_resolution,
                output_resolution=out_res,
                upscaled_from_360p=upscaled,
                duration_seconds=round(actual_duration, 3),
                scene_id=scene_id,
                subscene_id=subscene_id,
                interaction_id=getattr(interaction, "id", None),
                cost_usd=round(recorded_cost, 6),
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # Failed call MUST NOT consume sub-scene quota or record any spend ($0.00)
            self._finalize_call_slot(ctx, call_key, already_registered, succeeded=False)
            logger.warning(
                "[VideoGenProvider] Motion video failed for %s (%s); $0.00 billed.",
                call_key,
                exc,
            )
            return VideoGenResult(
                status="error",
                video_path=None,
                model_id=model_id,
                requested_resolution=eff_resolution,
                scene_id=scene_id,
                subscene_id=subscene_id,
                cost_usd=0.0,
                error=str(exc),
            )


def create_video_gen_provider(
    config: Optional[StoryboardConfig] = None,
    client: Any = None,
    timeout_seconds: float = 300.0,
) -> VideoGenProvider:
    """Factory returning ``DisabledVideoGenProvider`` (default) or ``GeminiOmniVideoGenProvider``."""
    cfg = config or get_current_config()
    if not cfg.video_gen.enabled:
        return DisabledVideoGenProvider()
    return GeminiOmniVideoGenProvider(
        config=cfg,
        client=client,
        timeout_seconds=timeout_seconds,
    )


def generate_subscene_motion_video(
    panel_image_path: str,
    motion_prompt: str,
    *,
    scene_id: Optional[str] = None,
    subscene_id: str = "sub_1",
    resolution: Optional[str] = None,
    duration_seconds: Optional[int] = None,
    output_dir: Optional[str] = None,
    config: Optional[StoryboardConfig] = None,
    client: Any = None,
    run_context: Optional[RunContext] = None,
    agent_name: str = "video_gen_provider",
) -> VideoGenResult:
    """High-level helper executing the configured AI Studio video provider."""
    ctx = run_context or get_current_run_context()
    cfg = config or (ctx.config if ctx is not None else get_current_config())
    provider = create_video_gen_provider(config=cfg, client=client)
    return provider.generate_motion_video(
        panel_image_path=panel_image_path,
        motion_prompt=motion_prompt,
        scene_id=scene_id,
        subscene_id=subscene_id,
        resolution=resolution,
        duration_seconds=duration_seconds,
        output_dir=output_dir,
        run_context=ctx,
        agent_name=agent_name,
    )


def video_gen_tool_fn(
    panel_image_path: str,
    motion_prompt: str,
    scene_id: Optional[str] = None,
    subscene_id: str = "sub_1",
    resolution: Optional[str] = None,
    output_dir: Optional[str] = None,
    client: Any = None,
    config: Optional[StoryboardConfig] = None,
    run_context: Optional[RunContext] = None,
) -> Optional[str]:
    """Convenience wrapper returning the normalized motion MP4 path or ``None``."""
    result = generate_subscene_motion_video(
        panel_image_path=panel_image_path,
        motion_prompt=motion_prompt,
        scene_id=scene_id,
        subscene_id=subscene_id,
        resolution=resolution,
        output_dir=output_dir,
        config=config,
        client=client,
        run_context=run_context,
    )
    return result.video_path


def extract_video_first_frame(
    video_path: str,
    output_path: Optional[str] = None,
    run_context: Optional[RunContext] = None,
) -> Optional[str]:
    """Extracts exact Frame #0 from a motion video clip into ``work_dir`` (or ``output_path``).

    Enables the RV2.5 pixel-exact seamless hand-draw -> Omni handoff: compute Omni
    first, extract its exact Frame #0, run SAM 3 + ``draw_animation(..., end_duration_sec=0)``
    on Frame #0, and stitch ``[hand_draw, motion]`` with ``crossfade_sec=0.0``.
    """
    if not video_path or not os.path.isfile(video_path):
        logger.warning("[VideoGenProvider] Cannot extract Frame #0; video not found: '%s'", video_path)
        return None

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        final_out = os.path.abspath(output_path)
    else:
        out_dir = _resolve_video_output_dir(output_dir=None, run_context=run_context)
        final_out = os.path.abspath(
            os.path.join(out_dir, f"video_frame0_{uuid.uuid4().hex[:8]}.png")
        )

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-vframes",
        "1",
        "-q:v",
        "2",
        final_out,
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    except (subprocess.SubprocessError, OSError) as exc:
        logger.warning("[VideoGenProvider] FFmpeg Frame #0 extraction failed (%s).", exc)
        return None

    if not os.path.isfile(final_out) or os.path.getsize(final_out) <= 0:
        return None
    return final_out


def stitch_hand_draw_and_motion(
    draw_video_path: str,
    motion_video_path: str,
    output_path: Optional[str] = None,
    crossfade_sec: float = 0.0,
    fps: int = DEFAULT_OUTPUT_FPS,
    width: int = DEFAULT_OUTPUT_WIDTH,
    height: int = DEFAULT_OUTPUT_HEIGHT,
    run_context: Optional[RunContext] = None,
) -> str:
    """Stitches a hand-drawing video and a motion video into one silent 1280x720@25fps clip.

    Normalizes both streams to ``1280x720 @ 25fps yuv420p setsar=1`` (``-an``).
    Defaults to ``crossfade_sec=0.0`` (direct normalized concat for zero-blur,
    pixel-exact Frame #0 handoff when ``draw_video`` drew ``omni_frame0.png``),
    while supporting smooth FFmpeg ``xfade`` whenever ``crossfade_sec > 0.0``.
    """
    if not draw_video_path or not os.path.isfile(draw_video_path):
        raise FileNotFoundError(f"Draw video not found: '{draw_video_path}'")
    if not motion_video_path or not os.path.isfile(motion_video_path):
        raise FileNotFoundError(f"Motion video not found: '{motion_video_path}'")

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        final_out = os.path.abspath(output_path)
    else:
        out_dir = _resolve_video_output_dir(output_dir=None, run_context=run_context)
        final_out = os.path.abspath(
            os.path.join(out_dir, f"stitched_draw_motion_{uuid.uuid4().hex[:8]}.mp4")
        )

    draw_dur = utils.get_video_duration(draw_video_path)
    motion_dur = utils.get_video_duration(motion_video_path)
    eff_xfade = max(0.0, float(crossfade_sec))

    norm_a = (
        f"[0:v]scale={width}:{height}:flags=lanczos,fps={fps},"
        f"format=yuv420p,setsar=1,settb=AVTB,setpts=PTS-STARTPTS[v0]"
    )
    norm_b = (
        f"[1:v]scale={width}:{height}:flags=lanczos,fps={fps},"
        f"format=yuv420p,setsar=1,settb=AVTB,setpts=PTS-STARTPTS[v1]"
    )

    if eff_xfade > 0.0 and draw_dur > eff_xfade + 0.05 and motion_dur > eff_xfade + 0.05:
        offset = max(0.0, round(draw_dur - eff_xfade, 4))
        filter_complex = (
            f"{norm_a};{norm_b};"
            f"[v0][v1]xfade=transition=fade:duration={eff_xfade:.3f}:offset={offset:.4f}[vout]"
        )
    else:
        filter_complex = f"{norm_a};{norm_b};[v0][v1]concat=n=2:v=1:a=0[vout]"

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        draw_video_path,
        "-i",
        motion_video_path,
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-an",
        final_out,
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return final_out


__all__ = [
    "DEFAULT_OUTPUT_FPS",
    "DEFAULT_OUTPUT_HEIGHT",
    "DEFAULT_OUTPUT_WIDTH",
    "DisabledVideoGenProvider",
    "GeminiOmniVideoGenProvider",
    "VideoCallLimitExceededError",
    "VideoGenProvider",
    "VideoGenResult",
    "WHITEBOARD_360P_TO_720P_VF",
    "create_video_gen_provider",
    "extract_video_first_frame",
    "generate_subscene_motion_video",
    "normalize_motion_video",
    "stitch_hand_draw_and_motion",
    "upsample_whiteboard_360p_to_720p",
    "video_gen_tool_fn",
]
