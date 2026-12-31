---
name: storyboard-music-composer
description: >-
  Zero-API-cost chapter-reactive organic musical soundtrack composer for Storyboard AI
  Studio. Use when designing and rendering warm acoustic/lo-fi background scores
  (plucked strings, felt/Rhodes chords, upright bass/cello pad, soft brushed percussion)
  via sb_render_procedural_music ($0.00) instead of paid Lyria BGM.
---

# Storyboard Music Composer (`$0.00` Organic Code-Composed Soundtracks)

Design warm, genuinely musical, chapter-reactive stereo background scores using
Antigravity natively (`$0.00` LLM spend) and render them locally via
`sb_render_procedural_music` (`$0.00` media spend — zero Lyria API calls, zero harsh
8-bit beeps!).

Read the exact score specification and DSP instrument reference on demand:
- Pure-NumPy Organic Music Engine API: [music_primitives_api.md](./references/music_primitives_api.md)

## Composition Rules

1. **Always Prefer `$0.00` Code Music Over Lyria**:
   - Keep `bgm.enabled=false` (Lyria OFF) and `bgm.procedural_music_enabled=true` ON by
     default.
   - Render a clean stereo 44.1 kHz 16-bit WAV soundtrack tailored to each chapter's
     narrative mood, then pass `procedural_music_path` into `sb_assemble_master` so
     FFmpeg `sidechaincompress` ducks the music smoothly under `Host`/`CoHost` speech at
     `-22 dB`.
2. **Match Every Chapter's Emotional Arc**:
   - Map each chapter's `music_mood` from `ProductionPlan` to one of the 5 calibrated
     organic mood presets (`playful_anecdote`, `curious_explainer`, `dramatic_tension`,
     `warm_uplifting`, `rhythmic_poem`) — or craft custom section progressions (key,
     tempo BPM, chord sequence, warm plucked arpeggios, upright bass, soft brushed
     percussion) with smooth crossfades between chapters!
   - When a chapter contains a playful 2–4 line rhyme (`story_device == "rhyme"`), switch
     that section to `"rhythmic_poem"` for a subtle bouncy pizzicato groove.
3. **Speech-Friendly Arrangement Discipline**:
   - Keep arrangements spacious, warm, and mid-frequency-light (warm Rhodes/felt chords,
     Karplus-Strong plucked acoustic guitar/harp/pizzicato, soft upright bass/cello pad,
     gentle brushed shaker) so human `Host` & `CoHost` voices stay 100% crisp and intelligible.
   - Never use harsh square/sawtooth lead synths or loud percussion crashes.

## Workflow Steps

1. **Read Chapter Durations & Moods**:
   - Inspect `manifest.json` (`planned_scenes` + completed chapter durations) to compute
     total body duration `duration_sec` and ordered chapter `music_mood` transitions.
2. **Author `score_spec` JSON (`$0.00`)**:
   - Compose a clean `score_spec` dictionary following
     [music_primitives_api.md](./references/music_primitives_api.md) with chapter-aligned
     sections, chord progressions, tempos (`72–112 BPM`), and instrument balances.
3. **Render & Cache Locally (`$0.00`)**:
   - Call `sb_render_procedural_music(run_dir, score_spec, duration_sec, output_name?, save_to_library=true)`.
   - Verify returned `max_abs <= 0.85` (peak `<= -1.5 dBFS`, zero clipping), non-silent
     `rms_db`, and `cost_usd == 0.0`.
4. **Wire Into Master Assembly**:
   - Pass the returned `audio_path` as `procedural_music_path` to
     `sb_assemble_master(run_dir, procedural_music_path=...)` so the score ducks
     gracefully beneath the dual-voice narration alongside `$0.00` Studio SFX!
