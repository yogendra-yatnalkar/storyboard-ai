# ProductionPlan & MotionDirectivePlan Schema Reference

Use this exact JSON structure when passing plans to `sb_save_plan(run_dir, production_plan, motion_plan)`.

## 1. `ProductionPlan` JSON Schema

```json
{
  "title": "Concise Documentary Title",
  "topic": "Original user topic or prompt",
  "target_language": "english",
  "script_editable": true,
  "audio_locked": false,
  "modality": "text_topic",
  "color_bible": {
    "primary_hex": "#1B4F72",
    "primary_name": "Sovereign Cobalt",
    "secondary_hex": "#D4A017",
    "secondary_name": "Treasury Gold"
  },
  "bgm_mood_prompt": "",
  "clarifying_questions": [
    {
      "id": "audience",
      "question": "Should pacing target general viewers or finance professionals?",
      "default": "General viewers",
      "options": ["General viewers", "Finance professionals"],
      "reason": "Calibrates chart detail and narration cadence."
    }
  ],
  "local_assets": [
    {
      "source": "local",
      "name": "photo.png",
      "path_or_query": "D:/assets/photo.png",
      "modality": "image",
      "scene_numbers": [1],
      "notes": "User-provided subject photo"
    }
  ],
  "web_references": [
    {
      "source": "web",
      "name": "Bretton Woods Hotel",
      "path_or_query": "Mount Washington Hotel Bretton Woods 1944",
      "modality": "image",
      "scene_numbers": [2],
      "notes": "Architectural likeness reference"
    }
  ],
  "scenes": [
    {
      "part_number": 1,
      "scene_id": "part_1",
      "title": "Chapter 1: Why Currencies Move",
      "synopsis": "Introduces global currency demand using trade and travel.",
      "execution_group": 1,
      "use_prev_scene_ref": false,
      "selective_colors": ["Sovereign Cobalt #1B4F72", "Treasury Gold #D4A017"],
      "search_queries": ["Reserve Bank of India Mumbai headquarters"],
      "local_asset_refs": [],
      "visual_style": "Clean full-bleed 16:9 minimalist whiteboard marker line art on #FFFFFF",
      "visual_cues": "Leave top 22% open white space for post-video SVG callouts",
      "voice_direction": "Warm, articulate cafe-friend documentary host & curious co-host",
      "vocal_cadence": "Calm, unhurried 112 WPM (0.88x speed) with natural breath pauses",
      "music_mood": "playful_anecdote",
      "subscenes": [
        {
          "subscene_number": 1,
          "speaker": "Host",
          "voice_style": "warm, playful, unhurried cafe storyteller",
          "speaking_pace": "relaxed",
          "story_device": "hook_anecdote",
          "narration": "Picture a giant container ship slicing through open waves. <short pause> Inside every single box sits a silent price tag negotiated between two currencies.",
          "visual_description": "Full-bleed 16:9 minimalist whiteboard drawing of a container ship leaving a busy harbor toward a distant skyline, bold black marker contours with Sovereign Cobalt water ripples and Treasury Gold shipping containers, pure #FFFFFF background, open top 22% whitespace, strictly text-free with zero letters, numbers, or symbols.",
          "text_callout": {
            "text": "GLOBAL TRADE SETS THE PRICE",
            "subtitle": "FX Markets • $9.6T Daily",
            "style": "card",
            "color": "#1B4F72",
            "placement_hint": "top"
          },
          "is_motion_candidate": true,
          "motion_prompt": "Gentle container ship gliding forward across cobalt ink ripples with rising smoke puffs from funnel, crisp whiteboard style"
        }
      ]
    }
  ]
}
```

### Grid Layout Sub-Scene Counts
- `grid_layout: "2x2"` (default): **4** sub-scenes per scene (`1360x765` native full-bleed `16:9`).
- `grid_layout: "3x2"`: **6** sub-scenes per scene.
- `grid_layout: "3x3"`: **9** sub-scenes per scene.

---

## 2. `MotionDirectivePlan` JSON Schema

```json
{
  "directives": [
    {
      "part_number": 1,
      "subscene_number": 1,
      "motion_tier": "omni_hero",
      "resolution": "720p",
      "reason": "Opening cinematic harbor ship gliding across ocean waves",
      "motion_prompt": "Smooth container ship advancing across cobalt marker ripples"
    },
    {
      "part_number": 1,
      "subscene_number": 2,
      "motion_tier": "code_animation",
      "resolution": "720p",
      "reason": "Supply-and-demand currency curve requires razor-sharp native 720p SB.drawDataChart",
      "sb_primitives_hint": ["SB.drawDataChart", "SB.drawAnimatedArrow", "SB.drawFlowParticles"]
    }
  ]
}
```

### RV6 Field Values
- `music_mood` (scene-level): `"playful_anecdote"` | `"curious_explainer"` | `"dramatic_tension"` | `"warm_uplifting"` | `"rhythmic_poem"`.
- `speaker` (sub-scene): `"Host"` (warm storyteller, default `Sulafat`) or `"CoHost"` (curious friend, default `Puck`).
- `voice_style` (sub-scene): expressive per-beat style prompt forwarded to `SpeechMetadata(speaker, style)`.
- `speaking_pace` (sub-scene): `"slow"` | `"relaxed"` | `"normal"` | `"upbeat"`.
- `story_device` (sub-scene): `"hook_anecdote"` | `"eli5_question"` | `"analogy"` | `"explainer"` | `"rhyme"` | `"takeaway"`.

### Strict Routing Guardrails (Hook-First Ultra-Lean Omni)
- **Hard Opening-Hook Guarantee (`guarantee_opening_hook_omni=true`)**: Scene 1's opening
  action hook panel (Panel 1.1 whenever kinetic/non-diagram) ALWAYS gets the `#1`
  `omni_hero` (`720p`) slot — even on short 1-scene videos!
- `code_animation` is **mandatory** for charts, graphs, exchange-rate curves, diagrams,
  flowcharts, maps, timelines, and balance sheets — carrying **88%–92%+** of panels via
  Neon `window.SB.*` at `$0.00` motion API cost.
- `omni_hero` (`720p`) count `<= max_hero_clips_per_video` (default **`2`**).
- `omni_action` (`360p -> 720p`) count `<= max_action_clips_per_video` (default **`2`**).
- Total Omni fraction `(hero + action) / total_subscenes <= max_omni_ratio` (default **`0.12`**).
- Hard ceiling: **at most 1** Omni call per sub-scene (`max_calls_per_subscene == 1`).
