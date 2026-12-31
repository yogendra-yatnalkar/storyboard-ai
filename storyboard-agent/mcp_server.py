"""100% local on-demand Stdio MCP server for Storyboard AI Studio (AGY-Native).

Registers all 21 strictly non-LLM ``sb_*`` media tools from
``core.media_gateway`` on ``mcp.server.fastmcp.FastMCP``.

Lifecycle & safety:
- Launched automatically by Antigravity over local stdin/stdout pipes and exits
  cleanly on stdin EOF (zero remote hosting, zero TCP ports, zero daemon).
- Silently loads workspace / ``$HOME/.env`` via ``python-dotenv`` and NEVER
  prints secret values.
- Redirects tool ``stdout`` to ``stderr`` so accidental ``print(...)`` calls in
  underlying libraries never corrupt Stdio JSON-RPC framing.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from typing import Any, Callable, Dict, List, Optional

from mcp.server.fastmcp import FastMCP

# Ensure storyboard-agent root is importable regardless of working directory.
_AGENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _AGENT_DIR not in sys.path:
    sys.path.insert(0, _AGENT_DIR)

from core import media_gateway as gw  # noqa: E402  # pylint: disable=wrong-import-position

logging.basicConfig(
    stream=sys.stderr,
    level=logging.WARNING,
    format="[storyboard-mcp] %(levelname)s %(name)s: %(message)s",
)

gw.load_environment_silently()


def _invoke_safe(func: Callable[..., Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
    """Run gateway operation while keeping stdout reserved exclusively for JSON-RPC."""
    with contextlib.redirect_stdout(sys.stderr):
        return func(**kwargs)


def create_mcp_server() -> FastMCP:
    """Create and configure the FastMCP server with all 21 ``sb_*`` tools."""
    server = FastMCP(
        name="storyboard-studio-tools",
        instructions=(
            "Strictly non-LLM media, rendering, procedural music, and governance tools for "
            "Storyboard AI Studio. Antigravity performs all LLM reasoning, vision QA, "
            "contact-sheet selection, SAM grouping, motion codegen, musical score composition, "
            "and translation natively."
        ),
    )

    @server.tool(name="sb_init_run")
    def sb_init_run(
        title: str = "",
        topic: str = "",
        run_dir: Optional[str] = None,
        output_base_dir: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
        user_instruction: str = "",
        explicit_target_language: Optional[str] = None,
        max_run_usd: Optional[float] = None,
        enforce_hard_cap: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Allocate run directory, write manifest + cost report, ensure SFX library."""
        return _invoke_safe(
            gw.sb_init_run,
            title=title,
            topic=topic,
            run_dir=run_dir,
            output_base_dir=output_base_dir,
            overrides=overrides,
            user_instruction=user_instruction,
            explicit_target_language=explicit_target_language,
            max_run_usd=max_run_usd,
            enforce_hard_cap=enforce_hard_cap,
        )

    @server.tool(name="sb_ingest_assets")
    def sb_ingest_assets(
        run_dir: str,
        user_prompt: str = "",
        file_paths: Optional[List[str]] = None,
        folder_paths: Optional[List[str]] = None,
        script_editable: Optional[bool] = None,
        audio_locked: Optional[bool] = None,
        video_intent: Optional[str] = None,
        explicit_language: Optional[str] = None,
        extract_pdf_images: bool = True,
    ) -> Dict[str, Any]:
        """Ingest text, PDFs, DOCX, local images, audio, video, or folders ($0.00)."""
        return _invoke_safe(
            gw.sb_ingest_assets,
            run_dir=run_dir,
            user_prompt=user_prompt,
            file_paths=file_paths,
            folder_paths=folder_paths,
            script_editable=script_editable,
            audio_locked=audio_locked,
            video_intent=video_intent,
            explicit_language=explicit_language,
            extract_pdf_images=extract_pdf_images,
        )

    @server.tool(name="sb_save_plan")
    def sb_save_plan(
        run_dir: str,
        plan: Dict[str, Any],
        motion_plan: Optional[Dict[str, Any]] = None,
        source_verbatim_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate ProductionPlan + MotionDirectivePlan, enforce verbatim/Omni caps, save manifest."""
        return _invoke_safe(
            gw.sb_save_plan,
            run_dir=run_dir,
            plan=plan,
            motion_plan=motion_plan,
            source_verbatim_text=source_verbatim_text,
        )

    @server.tool(name="sb_checkpoint_scene")
    def sb_checkpoint_scene(
        run_dir: str,
        scene_number: int,
        status: str,
        scene_video_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        grid_image_path: Optional[str] = None,
        reference_image_paths: Optional[List[str]] = None,
        duration_seconds: float = 0.0,
        narration: str = "",
        subscenes: Optional[List[Dict[str, Any]]] = None,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically checkpoint a completed or failed scene to manifest.json."""
        return _invoke_safe(
            gw.sb_checkpoint_scene,
            run_dir=run_dir,
            scene_number=scene_number,
            status=status,
            scene_video_path=scene_video_path,
            audio_path=audio_path,
            grid_image_path=grid_image_path,
            reference_image_paths=reference_image_paths,
            duration_seconds=duration_seconds,
            narration=narration,
            subscenes=subscenes,
            error=error,
        )

    @server.tool(name="sb_get_cost_report")
    def sb_get_cost_report(run_dir: str) -> Dict[str, Any]:
        """Return live itemized cost_report.json summary and remaining budget."""
        return _invoke_safe(gw.sb_get_cost_report, run_dir=run_dir)

    @server.tool(name="sb_build_ref_contact_sheet")
    def sb_build_ref_contact_sheet(
        run_dir: str,
        query: str,
        max_candidates: int = 8,
        exclude_urls: Optional[List[str]] = None,
        grounding_urls: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Search free image cascade & build numbered contact sheet PNG for AGY read_file ($0)."""
        return _invoke_safe(
            gw.sb_build_ref_contact_sheet,
            run_dir=run_dir,
            query=query,
            max_candidates=max_candidates,
            exclude_urls=exclude_urls,
            grounding_urls=grounding_urls,
        )

    @server.tool(name="sb_download_selected_refs")
    def sb_download_selected_refs(
        run_dir: str,
        urls: List[str],
        query: str = "reference",
        max_references: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Download AGY-selected reference URLs and normalize .webp/RGBA/CMYK to RGB PNG."""
        return _invoke_safe(
            gw.sb_download_selected_refs,
            run_dir=run_dir,
            urls=urls,
            query=query,
            max_references=max_references,
        )

    @server.tool(name="sb_generate_grid")
    def sb_generate_grid(
        run_dir: str,
        scene_plan: Dict[str, Any],
        scene_number: int = 1,
        reference_image_paths: Optional[List[str]] = None,
        color_bible: Optional[Dict[str, str]] = None,
        layout: Optional[str] = None,
        image_size: Optional[str] = None,
        style_override: Optional[str] = None,
        retry_drop_refs: bool = True,
    ) -> Dict[str, Any]:
        """Generate zero-text 2K storyboard grid via Nano Banana 3 with auto ref-drop retry."""
        return _invoke_safe(
            gw.sb_generate_grid,
            run_dir=run_dir,
            scene_plan=scene_plan,
            scene_number=scene_number,
            reference_image_paths=reference_image_paths,
            color_bible=color_bible,
            layout=layout,
            image_size=image_size,
            style_override=style_override,
            retry_drop_refs=retry_drop_refs,
        )

    @server.tool(name="sb_slice_grid")
    def sb_slice_grid(
        run_dir: str,
        grid_image_path: str,
        layout: Optional[str] = None,
        target_width: Optional[int] = None,
        target_height: Optional[int] = None,
        full_bleed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Slice storyboard grid into borderless 16:9 panels with near-white paper lift ($0)."""
        return _invoke_safe(
            gw.sb_slice_grid,
            run_dir=run_dir,
            grid_image_path=grid_image_path,
            layout=layout,
            target_width=target_width,
            target_height=target_height,
            full_bleed=full_bleed,
        )

    @server.tool(name="sb_sam3_segment")
    def sb_sam3_segment(
        run_dir: str,
        image_path: str,
        semantic_groups: List[str],
        scene_id: Optional[str] = None,
        subscene_id: Optional[str] = None,
        extract_rgba_layers: bool = True,
    ) -> Dict[str, Any]:
        """Run Cloud Run SAM 3 segmentation directly with AGY-authored semantic groups (0 LLM)."""
        return _invoke_safe(
            gw.sb_sam3_segment,
            run_dir=run_dir,
            image_path=image_path,
            semantic_groups=semantic_groups,
            scene_id=scene_id,
            subscene_id=subscene_id,
            extract_rgba_layers=extract_rgba_layers,
        )

    @server.tool(name="sb_generate_omni_motion")
    def sb_generate_omni_motion(
        run_dir: str,
        panel_image_path: str,
        motion_prompt: str,
        scene_id: Optional[str] = None,
        subscene_id: str = "sub_1",
        resolution: Optional[str] = None,
        duration_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generate <=1 Gemini Omni motion clip per sub-scene and extract exact Frame #0 PNG."""
        return _invoke_safe(
            gw.sb_generate_omni_motion,
            run_dir=run_dir,
            panel_image_path=panel_image_path,
            motion_prompt=motion_prompt,
            scene_id=scene_id,
            subscene_id=subscene_id,
            resolution=resolution,
            duration_seconds=duration_seconds,
        )

    @server.tool(name="sb_render_hand_draw")
    def sb_render_hand_draw(
        run_dir: str,
        image_path: str,
        segmentation_json_path: Optional[str] = None,
        target_duration_sec: Optional[float] = None,
        end_duration_sec: float = 0.0,
        draw_style: Optional[str] = None,
        fps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Render continuous ink-stroke hand-drawing MP4 animation ($0.00)."""
        return _invoke_safe(
            gw.sb_render_hand_draw,
            run_dir=run_dir,
            image_path=image_path,
            segmentation_json_path=segmentation_json_path,
            target_duration_sec=target_duration_sec,
            end_duration_sec=end_duration_sec,
            draw_style=draw_style,
            fps=fps,
        )

    @server.tool(name="sb_render_canvas_animation")
    def sb_render_canvas_animation(
        run_dir: str,
        panel_image_path: str,
        js_render_code: str,
        duration_sec: float,
        segmentation_json_path: Optional[str] = None,
        layers: Optional[List[Dict[str, Any]]] = None,
        backdrop_path: Optional[str] = None,
        fps: Optional[int] = None,
        allow_fallback: bool = False,
        scene_id: Optional[str] = None,
        subscene_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate & render window.SB.* Canvas 2D/WebGL JS offline with preview frame ($0)."""
        return _invoke_safe(
            gw.sb_render_canvas_animation,
            run_dir=run_dir,
            panel_image_path=panel_image_path,
            js_render_code=js_render_code,
            duration_sec=duration_sec,
            segmentation_json_path=segmentation_json_path,
            layers=layers,
            backdrop_path=backdrop_path,
            fps=fps,
            allow_fallback=allow_fallback,
            scene_id=scene_id,
            subscene_id=subscene_id,
        )

    @server.tool(name="sb_render_and_overlay_svg")
    def sb_render_and_overlay_svg(
        run_dir: str,
        video_path: str,
        callouts: List[Dict[str, Any]],
        panel_image_path: Optional[str] = None,
        color_bible: Optional[Dict[str, str]] = None,
        language: Optional[str] = None,
        fade_in_start_sec: float = 0.0,
        fade_in_dur_sec: float = 0.35,
        fade_out_dur_sec: float = 0.20,
        safe_top_zone_pct: float = 22.0,
        defer_to_master: Optional[bool] = None,
        scene_number: Optional[int] = None,
        subscene_number: Optional[int] = None,
        panel_id: Optional[str] = None,
        duration_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Render 2x-supersampled transparent RGBA <svg> into overlays/<lang>/ (deferrable to master)."""
        return _invoke_safe(
            gw.sb_render_and_overlay_svg,
            run_dir=run_dir,
            video_path=video_path,
            callouts=callouts,
            panel_image_path=panel_image_path,
            color_bible=color_bible,
            language=language,
            fade_in_start_sec=fade_in_start_sec,
            fade_in_dur_sec=fade_in_dur_sec,
            fade_out_dur_sec=fade_out_dur_sec,
            safe_top_zone_pct=safe_top_zone_pct,
            defer_to_master=defer_to_master,
            scene_number=scene_number,
            subscene_number=subscene_number,
            panel_id=panel_id,
            duration_sec=duration_sec,
        )

    @server.tool(name="sb_tts_and_align_scene")
    def sb_tts_and_align_scene(
        run_dir: str,
        beats: List[str],
        scene_id: str = "scene_01",
        language: Optional[str] = None,
        voice: Optional[str] = None,
        style_direction: Optional[str] = None,
        custom_vocabulary: Optional[List[str]] = None,
        enable_mastering: Optional[bool] = None,
        beat_speakers: Optional[List[str]] = None,
        beat_styles: Optional[List[str]] = None,
        dual_voice_enabled: Optional[bool] = None,
        secondary_voice: Optional[str] = None,
        speaking_rate: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Synthesize single-pass (dual- or single-voice) scene TTS narration & aligned beat slices."""
        return _invoke_safe(
            gw.sb_tts_and_align_scene,
            run_dir=run_dir,
            beats=beats,
            scene_id=scene_id,
            language=language,
            voice=voice,
            style_direction=style_direction,
            custom_vocabulary=custom_vocabulary,
            enable_mastering=enable_mastering,
            beat_speakers=beat_speakers,
            beat_styles=beat_styles,
            dual_voice_enabled=dual_voice_enabled,
            secondary_voice=secondary_voice,
            speaking_rate=speaking_rate,
        )

    @server.tool(name="sb_render_procedural_music")
    def sb_render_procedural_music(
        run_dir: str,
        score_spec: Optional[Dict[str, Any]] = None,
        duration_sec: float = 60.0,
        output_name: Optional[str] = None,
        save_to_library: bool = True,
    ) -> Dict[str, Any]:
        """Render $0.00 pure-NumPy organic musical soundtrack WAV from a score spec (0 LLM)."""
        return _invoke_safe(
            gw.sb_render_procedural_music,
            run_dir=run_dir,
            score_spec=score_spec,
            duration_sec=duration_sec,
            output_name=output_name,
            save_to_library=save_to_library,
        )

    @server.tool(name="sb_stitch_subscene")
    def sb_stitch_subscene(
        run_dir: str,
        audio_path: str,
        draw_video_path: str,
        motion_video_path: Optional[str] = None,
        liveliness_video_path: Optional[str] = None,
        callouts: Optional[List[Dict[str, Any]]] = None,
        panel_image_path: Optional[str] = None,
        color_bible: Optional[Dict[str, str]] = None,
        language: Optional[str] = None,
        scene_id: Optional[str] = None,
        subscene_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Stitch draw -> motion -> liveliness + post-video 720p SVG + exact A/V sync ($0)."""
        return _invoke_safe(
            gw.sb_stitch_subscene,
            run_dir=run_dir,
            audio_path=audio_path,
            draw_video_path=draw_video_path,
            motion_video_path=motion_video_path,
            liveliness_video_path=liveliness_video_path,
            callouts=callouts,
            panel_image_path=panel_image_path,
            color_bible=color_bible,
            language=language,
            scene_id=scene_id,
            subscene_id=subscene_id,
        )

    @server.tool(name="sb_assemble_scene")
    def sb_assemble_scene(
        run_dir: str,
        scene_number: int,
        subscene_video_paths: List[str],
        draw_windows: Optional[List[List[float]]] = None,
        callout_times: Optional[List[float]] = None,
        transition: Optional[str] = None,
        transition_sec: Optional[float] = None,
        breath_sec: Optional[float] = None,
        enable_sfx: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Assemble chapter video with fadewhite breaths and $0 procedural Studio SFX."""
        return _invoke_safe(
            gw.sb_assemble_scene,
            run_dir=run_dir,
            scene_number=scene_number,
            subscene_video_paths=subscene_video_paths,
            draw_windows=draw_windows,
            callout_times=callout_times,
            transition=transition,
            transition_sec=transition_sec,
            breath_sec=breath_sec,
            enable_sfx=enable_sfx,
        )

    @server.tool(name="sb_assemble_master")
    def sb_assemble_master(
        run_dir: str,
        scene_video_paths: Optional[List[str]] = None,
        title: Optional[str] = None,
        language: Optional[str] = None,
        color_bible: Optional[Dict[str, str]] = None,
        custom_vocabulary: Optional[List[str]] = None,
        allow_partial_assembly: bool = False,
        enable_intro_outro: Optional[bool] = None,
        enable_bgm: Optional[bool] = None,
        bgm_mood_prompt: Optional[str] = None,
        enable_ambient_bed: Optional[bool] = None,
        procedural_music_path: Optional[str] = None,
        enable_procedural_music: Optional[bool] = None,
        cleanup_work: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Assemble master movie with 100% chapter check, procedural music/ambient bed, intro/outro & subs."""
        return _invoke_safe(
            gw.sb_assemble_master,
            run_dir=run_dir,
            scene_video_paths=scene_video_paths,
            title=title,
            language=language,
            color_bible=color_bible,
            custom_vocabulary=custom_vocabulary,
            allow_partial_assembly=allow_partial_assembly,
            enable_intro_outro=enable_intro_outro,
            enable_bgm=enable_bgm,
            bgm_mood_prompt=bgm_mood_prompt,
            enable_ambient_bed=enable_ambient_bed,
            procedural_music_path=procedural_music_path,
            enable_procedural_music=enable_procedural_music,
            cleanup_work=cleanup_work,
        )

    @server.tool(name="sb_audit_video")
    def sb_audit_video(
        run_dir: str,
        video_path: Optional[str] = None,
        extract_keyframes: int = 6,
        sample_interval_sec: float = 0.5,
    ) -> Dict[str, Any]:
        """Audit video via ffprobe, volumedetect, OpenCV motion %, and extract QA keyframes ($0)."""
        return _invoke_safe(
            gw.sb_audit_video,
            run_dir=run_dir,
            video_path=video_path,
            extract_keyframes=extract_keyframes,
            sample_interval_sec=sample_interval_sec,
        )

    @server.tool(name="sb_translate_video")
    def sb_translate_video(
        run_dir: str,
        target_language: str,
        translated_segments: List[Dict[str, Any]],
        voice_name: Optional[str] = None,
        master_clean_path: Optional[str] = None,
        color_bible: Optional[Dict[str, str]] = None,
        burn_subtitles_flag: bool = True,
        procedural_music_path: Optional[str] = None,
        translated_overlays: Optional[List[Dict[str, Any]]] = None,
        word_pop: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Synthesize AGY-translated segments -> remux onto master_clean + translated SVGs + word-pop subs."""
        return _invoke_safe(
            gw.sb_translate_video,
            run_dir=run_dir,
            target_language=target_language,
            translated_segments=translated_segments,
            voice_name=voice_name,
            master_clean_path=master_clean_path,
            color_bible=color_bible,
            burn_subtitles_flag=burn_subtitles_flag,
            procedural_music_path=procedural_music_path,
            translated_overlays=translated_overlays,
            word_pop=word_pop,
        )

    return server


mcp = create_mcp_server()


def main() -> None:
    """Run local Stdio MCP server (exits cleanly when stdin closes)."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
