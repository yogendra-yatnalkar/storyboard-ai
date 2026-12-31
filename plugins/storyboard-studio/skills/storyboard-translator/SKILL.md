---
name: storyboard-translator
description: >-
  Zero-LLM-cost video translation and Unicode subtitling workflow for Storyboard AI
  Studio. Use when the user asks to translate or dub an existing storyboard video
  into another language (e.g. Hindi, Marathi, Spanish, Japanese) reusing transcript.json
  and master_clean.mp4 with zero re-transcription calls.
---

# Storyboard Translator (Zero-LLM Dubbing, Swappable Multilingual SVGs & Word-Pop Subtitles)

Translate an existing Storyboard AI Studio run into any target language by performing
timing-aware translation (both spoken narration AND vector SVG callouts) natively inside
Antigravity (`$0.00` LLM spend) and calling `sb_translate_video` strictly for target
dual-voice TTS synthesis, `$0.00` organic music preservation, swappable target-language
SVG compositing onto `master_clean.mp4`, and crisp HarfBuzz Unicode word-pop subtitles
(including Devanagari complex shaping).

## Workflow Steps

1. **Locate Source Artifacts (`$0.00`)**:
   - Inspect `<run_dir>/transcript.json`, `<run_dir>/manifest.json`, and (if present)
     `<run_dir>/svg_overlays.json` via `read_file`.
   - Confirm `<run_dir>/master_clean.mp4` exists (100% subtitle-free AND callout-free
     clean master when `defer_svg_to_master=true`, so new subtitles and translated SVGs
     never collide with the source language!).
   - **Never re-transcribe the source video** when `transcript.json` is already present.
2. **Translate Segments & SVG Callouts Natively Inside Antigravity (`$0.00`)**:
   - Translate each segment from `transcript.json` into the requested `target_language`
     preserving exact `segment_id`, `start_sec`, `end_sec`, optional `speaker`
     (`Host`/`CoHost`), `style`, `speaking_rate`, and natural spoken duration (match
     syllable/word pace closely so dubbed TTS fits each scene window smoothly!).
   - If `svg_overlays.json` exists, translate each overlay's `title` and `subtitle`
     concisely into the target script (`translated_overlays`) keeping exact `overlay_id`,
     `start_sec`, `end_sec`, `accent_hex`, and `position`.
   - For Indic languages (Hindi, Marathi, Tamil, Telugu, etc.), use proper native Unicode
     script (e.g., Devanagari with `।`) and preserve proper nouns/acronyms cleanly.
3. **Synthesize Dual-Voice TTS, Swap Target SVGs, Preserve Music & Burn Word-Pop Subtitles**:
   - Call `sb_translate_video(run_dir, target_language, translated_segments, voice_name?, burn_subtitles_flag=true, procedural_music_path?, translated_overlays?, word_pop=true)`.
   - The gateway synthesizes target TTS (`gemini-3.8-flash-tts`, supporting dual-voice
     `Host`/`CoHost` + `0.88x` pacing), aligns timing cleanly, preserves the `$0.00`
     organic soundtrack when available, renders target-language SVGs into
     `<run_dir>/overlays/<target_lang>/` and composites them onto `master_clean.mp4`,
     optionally runs 1 `gemini-transcribe-1` pass on `translated_audio_<lang>.wav` when
     `word_pop=true` (`subtitles.translated_word_pop=true`) for frame-accurate color-pop
     word highlighting (gracefully falling back to proportional chunked cues if unavailable),
     writes `subtitles_<lang>.srt` + `master_subtitled_<lang>.mp4`, updates `manifest.json`,
     and records exact incremental cost into `cost_report.json`.
4. **Visual Subtitle & SVG Overlay Verification & Delivery**:
   - Call `sb_audit_video(run_dir, translated_video_path)` and visually inspect at least
     2 extracted keyframes via `read_file(MediaResolution="high")` to confirm crisp
     Unicode / Devanagari conjunct shaping on BOTH subtitles and translated SVG callouts,
     zero double-burned source text, and zero clipping.
   - Report the output paths (`master_subtitled_<lang>.mp4`, `subtitles_<lang>.srt`,
     `overlays/<target_lang>/`) and exact incremental USD cost from `sb_get_cost_report(run_dir)`.
