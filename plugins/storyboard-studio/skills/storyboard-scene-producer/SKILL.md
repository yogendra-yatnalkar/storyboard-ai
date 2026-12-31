---
name: storyboard-scene-producer
description: >-
  Per-chapter production runbook for Storyboard AI Studio covering free contact-sheet
  reference selection, dual-path 2K 2x2 zero-text grid generation (AGY image-generator
  or Nano Banana API), high-res Vision QA, post-video 720p SVG callouts, SAM 3 group
  authoring, audio-first TTS, Omni/Canvas motion, and chapter assembly. Use when
  producing or recovering an individual chapter/scene.
---

# Storyboard Scene Producer (Per-Chapter Execution)

Produce one complete, verified chapter video (`part_<N>_master.mp4`) and checkpoint it
into `manifest.json`. Read [vision_qa_rubric.md](./references/vision_qa_rubric.md)
before performing Vision QA on sliced panels.

## Step-by-Step Chapter Pipeline

1. **Free Reference Search & AGY Vision Selection (`$0.00`)**:
   - Skip if `skip_web_refs=true` or scene has no `search_queries`.
   - For each query, call `sb_build_ref_contact_sheet(run_dir, query, max_candidates=8)`.
   - Inspect the returned `contact_sheet_path` via `read_file(MediaResolution="high")`
     (watermarked stock photos are totally fine — pick clearest likeness!).
   - Cap total references per scene to **`<= 3`** (combining local assets + `prev_scene_ref`
     + selected web winners). Call `sb_download_selected_refs(run_dir, urls, query?)`
     which normalizes `.webp`/RGBA/CMYK cleanly to RGB `.png`.

2. **Full-Bleed `16:9` `2x2` Zero-Text Grid Generation (Dual Path)**:
   - Prompt strictly for **pure `#FFFFFF` background**, bold crisp black ink contours,
     exact 2-hex `color_bible` selective accents, open top-22% safe zone, and
     **STRICTLY ZERO raster text, numbers, letters, labels, or currency symbols**.
   - **Path A — Zero-API-Cost AGY Native (`image-generator` subagent, `$0.00`)**:
     - Recommended for general whiteboard scenes without heavy custom photo-likeness
       conditioning! Invoke Antigravity's built-in `image-generator` to generate a
       `16:9` `2x2` grid (saves `.jpg`, works natively with `sb_slice_grid`).
     - If capacity `503`, layout failure, or photo-likeness reference conditioning is
       needed, fall back cleanly to Path B.
   - **Path B — API-Key Bridge (`sb_generate_grid`, `~$0.052/grid`)**:
     - Calls `gemini-nano-banana-3` (`2K`, `minimal` thinking) with normalized RGB PNG
       references. Automatically drops external web references on retry if a
       ref-backed attempt fails!

3. **Borderless Slicing & High-Res Vision QA (`$0.00`)**:
   - Call `sb_slice_grid(run_dir, grid_image_path, layout="2x2")`.
   - Inspect the sliced panels natively via `read_file(MediaResolution="high")` using
     [vision_qa_rubric.md](./references/vision_qa_rubric.md):
     - Confirm crisp zero-text whiteboard art and full-bleed `16:9` framing.
     - For each panel, author:
       1. Optional **post-video `<svg>` callout spec** (only where concise header/stat
          badges strengthen clarity, placed strictly in verified whitespace!).
       2. **`3–5` coarse, non-overlapping SAM 3 semantic groups** (e.g.
          `["container ship", "harbor cranes", "skyline buildings", "water waves"]`)
          — never 10 fragmented micro-parts!

4. **Audio-First Single-Pass Dual-Voice Narration & Word Alignment**:
   - Call `sb_tts_and_align_scene(run_dir, beats, scene_id, language?, voice?, style_direction?, custom_vocabulary?, beat_speakers?, beat_styles?, dual_voice_enabled?, secondary_voice?, speaking_rate?)`
     FIRST so exact per-sub-scene `audio_dur` is known before rendering visuals!
   - Pass each beat's `speaker` (`"Host"` / `"CoHost"`) in `beat_speakers`, each beat's
     expressive `voice_style` in `beat_styles`, and `speaking_rate=0.88` (default calm pace)
     so Gemini 3.8 synthesizes natural two-voice modulated dialogue in ONE single-pass call
     at `$0.00` extra cost!

5. **Per-Sub-Scene Motion, SAM 3, Hand-Draw & Liveliness**:
   For each sub-scene `s` in `1..N` with exact duration `audio_dur`:
   - **If `motion_tier` is `omni_hero` (`720p`) or `omni_action` (`360p`)**:
     1. Call `sb_generate_omni_motion(run_dir, panel_image_path, motion_prompt, scene_id, subscene_id, resolution?)`
        which enforces `<= 1` call/sub-scene and extracts exact `video_frame0.png`.
     2. Call `sb_sam3_segment(run_dir, video_frame0_path, semantic_groups, scene_id, subscene_id)`
        (passes your AGY-authored groups — **0 LLM calls!**).
     3. Call `sb_render_hand_draw(run_dir, video_frame0_path, segmentation_json_path?, target_duration_sec?)`
        to draw Frame `#0` smoothly into a `0.0s`-crossfade handoff into Omni!
     4. If remaining `audio_dur - (draw_dur + omni_dur) > 1.5s`, follow
        `storyboard-liveliness-coder` on the Omni final frame for exact remaining duration!
   - **If `motion_tier == "code_animation"`**:
     1. Call `sb_sam3_segment(run_dir, panel_image_path, semantic_groups, scene_id, subscene_id)`.
     2. Call `sb_render_hand_draw(run_dir, panel_image_path, segmentation_json_path?, target_duration_sec?)`
        for opening draw (`4.0–7.0s`).
     3. Follow `storyboard-liveliness-coder` (`window.SB.*` Neon codegen + `sb_render_canvas_animation`)
        as the **primary post-drawing animator** for exact remaining duration!
   - **Post-Video Native 720p SVG & Exact Sub-Scene Stitch**:
     - If panel has a callout spec, call `sb_render_and_overlay_svg` post-video at native `1280x720`.
     - Call `sb_stitch_subscene` (`crossfade_sec=0.0` draw→Omni, audio-locked pacing, zero dead freezes).

6. **Assemble Chapter & Checkpoint**:
   - Call `sb_assemble_scene(run_dir, scene_number, subscene_video_paths, draw_windows?, callout_times?)`
     to join sub-scenes with calm `fadewhite` breaths and `$0.00` procedural Studio SFX.
   - Call `sb_checkpoint_scene(run_dir, scene_number, status="completed", scene_video_path=...)`
     so progress is persisted atomically in `manifest.json`.
