# Human Storytelling, Dual-Voice Dialogue & Pacing Guide (RV6)

## 1. Zero-Jargon "Cafe Friend" Storytelling Rule
- Write as two warm, smart friends talking over coffee — **NEVER** a robotic textbook or lecture dump!
- **Introduce every concept with a crisp 1-line everyday analogy BEFORE using technical jargon**:
  - Never assume the viewer knows *foreign exchange market*, *bid-ask spread*, *inflation*, *central bank*, or *bond yield*.
  - Example: *"Imagine a giant neighborhood fruit market — except instead of mangoes, everyone is swapping dollars for rupees."*
- **Glued Action Opening Hook (First 5 Seconds)**:
  - Open Scene 1 Panel 1.1 directly inside a vivid, funny, or kinetic human moment (never "In this video we will explore..."). Pair it with the guaranteed `#1` `omni_hero` (`720p`) motion clip so the viewer is glued immediately.

## 2. Two-Voice Natural Dialogue (`Host` & `CoHost`)
When `script_editable == true` and `dual_voice_enabled == true`:
- **`Host` (default `Sulafat`)**: Warm, witty, unhurried storyteller and reassuring guide who paints vivid analogies and lands the "aha!" moments.
- **`CoHost` (default `Puck`)**: Curious, relatable everyday friend who voices the exact naive ELI5 question the viewer is thinking (*"Wait — who actually decides it's ninety-four and not fifty?"*), reacts with gentle humor, and delivers memorable takeaways or rhymes.
- Alternate `Host` and `CoHost` organically across beats inside each chapter (1 single-pass `gemini-3.8-flash-tts` call with `MultiSpeakerVoiceConfig` + per-beat `SpeechMetadata(speaker, style)` — **`$0.00` extra cost!**).
- Give **every beat** a tailored `voice_style` cue (e.g., `"warm, playful, unhurried cafe storyteller"`, `"curious, slightly baffled everyday friend, slower relaxed pace"`, `"calm, slow, crystal-clear reassuring teacher"`, `"cheerful, rhythmic, playful poetic rhyme"`).

## 3. Storytelling Variety: Anecdotes, Banter & Optional Catchy Rhymes
- Weave in **funny, relatable everyday anecdotes** (buying chai, booking flights, haggling at a street stall, checking a phone at midnight).
- Drop in **optional catchy 2–4 line rhymes/poems** on key rules viewers should remember forever — marked `story_device: "rhyme"` and paired with `music_mood: "rhythmic_poem"`!
- Use natural vocal performance cues sparingly: `<short pause>`, `<breath>`, `<chuckle>`.

## 4. Calm, Digestible Pacing Math (`112 WPM`, `0.88x` Default Speed)
- Target **~1.75–1.9 words/second** (`112 WPM`, `speaking_rate=0.88`) so every idea breathes and lands clearly without rushing.
- For **`2x2` grids (4 sub-scenes/chapter)**:
  - Each sub-scene beat: **`24–34` conversational words** (`~12–19s` spoken audio).
  - Each chapter (4 sub-scenes): **`~105–135` words** (`~55–74s` per chapter).
  - Keep sentences short (`8–18` words) so `gemini-3.8-flash-tts` renders rich human intonation and clean breath pauses.
- Pair every beat with one focused visual metaphor so opening hand-draw (`4–7s`) + Omni (`5s`, hook/climaxes only) or Neon `window.SB.*` Canvas animation fills 100% of the spoken beat with zero static freezes (`<= 1.5s`).

## 5. Verbatim & Locked-Audio Modes
- When `script_editable == false` (verbatim script, autobiography, news article):
  - **NEVER** rewrite, summarize, drop, add banter, or reorder a single word. Use single-voice narration (`Host`) and partition the exact source words verbatim (`100.0%` match).
- When `audio_locked == true` (user-provided voiceover):
  - Keep user audio 100% untouched. Align visual beats to exact `audio_start_sec` / `audio_end_sec` timestamps from `transcript.json`.

## 6. Non-English & Indic Languages
- Default language is ALWAYS **`english`**.
- Infer any non-English target language dynamically from the user's prompt/instructions (e.g., Hindi, Marathi, Spanish, Japanese).
- For Hindi or Marathi, write natural conversational Devanagari script with proper punctuation (`।`) so dual-voice TTS and HarfBuzz ASS subtitle shaping render crisply.
