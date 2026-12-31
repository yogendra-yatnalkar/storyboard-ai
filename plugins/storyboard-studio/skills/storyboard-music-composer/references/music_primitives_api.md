# Pure-NumPy Organic Studio Music Engine API Reference (`music_primitives.py`)

Zero-external-dependency, `$0.00`, deterministic stereo 44.1 kHz 16-bit WAV synthesizer
backing MCP Tool #21 `sb_render_procedural_music`.

---

## 1. MCP Tool Signature

```python
sb_render_procedural_music(
    run_dir: str,
    score_spec: Dict[str, Any],
    duration_sec: float,
    output_name: Optional[str] = None,
    save_to_library: bool = True,
) -> Dict[str, Any]
```

**Returns**:
```json
{
  "audio_path": "<run_dir>/work/procedural_soundtrack.wav",
  "duration_sec": 62.5,
  "sample_rate": 44100,
  "channels": 2,
  "max_abs": 0.841395,
  "rms_db": -16.4,
  "sections_rendered": 3,
  "library_path": "<repo>/assets/bgm_library/...",
  "cost_usd": 0.0
}
```

---

## 2. Organic Acoustic / Lo-Fi DSP Primitives (Zero 8-Bit Beeps)

All instrument primitives return stereo float64 `(N, 2)` buffers at `MUSIC_SAMPLE_RATE = 44100`:

| Primitive | Key Parameters | Musical Role |
| :--- | :--- | :--- |
| `synth_plucked_string` | `freq_hz, duration_sec, velocity=0.78, damping=0.9945, brightness=0.52, instrument="acoustic_guitar"\|"harp"\|"pizzicato", pan=0.0, seed=42` | Karplus-Strong physical waveguide acoustic guitar, harp & pizzicato arpeggios/motifs |
| `synth_rhodes_chord` | `chord, duration_sec, velocity=0.75, base_octave=3, spread_sec=0.028, stereo_width=0.45, warmth=0.85, seed=101` | Warm felt piano / Rhodes electric piano harmonic bed with gentle stereo chorus |
| `synth_warm_bass_pad` | `freq_hz, duration_sec, velocity=0.72, style="cello_pad"\|"upright_bass", vibrato_hz=4.2, vibrato_depth_cents=9.0` | Mono-grounded upright bass / lyrical bowed cello harmonic pad |
| `synth_soft_percussion` | `kind="brush_shaker"\|"soft_kick"\|"muted_pulse"\|"rim_tap", duration_sec=0.14, velocity=0.65, pan=0.0, seed=303` | Silky brushed shaker, muted lo-fi pulse kick & woody rim tap |
| `apply_warm_reverb_and_master` | `audio, reverb_mix=0.26, lowpass_hz=6400.0, peak_dbfs=-1.5, fade_in_sec=0.8, fade_out_sec=1.5, seed=909` | Stereo warm hall IR reverb, vocal-friendly low-pass, peak `<= -1.5 dBFS`, zero clipping |

Theory & composition helpers: `resolve_mood_preset_name(mood)`, `midi_to_freq`, `note_to_midi`,
`note_to_freq`, `chord_to_freqs`, `build_default_documentary_score(chapter_moods, duration_sec, title="documentary")`,
and `render_musical_score(score_spec, duration_sec, output_path, save_to_library_dir=None)`.

---

## 3. Built-In `MOOD_PRESETS` (5 Calibrated Documentary Moods)

| Preset Name | BPM / Key | Chords | Instruments & Groove | Ideal Story Moment |
| :--- | :--- | :--- | :--- | :--- |
| `"playful_anecdote"` | `104 BPM` / G major | `Gmaj7, Em7, Cmaj7, D6` | `acoustic_guitar` + `upright_bass` + `cafe_groove` | Funny everyday openers, cafe-friend stories, hooks |
| `"curious_explainer"` | `96 BPM` / C major | `Cmaj7, Am7, Fmaj7, G6` | `acoustic_guitar` + `cello_pad` + `soft_pulse` | Step-by-step diagrams, ELI5 analogies, explainers |
| `"dramatic_tension"` | `86 BPM` / D minor | `Dm9, Bbmaj7, Gm7, A7sus4` | `harp` + `cello_pad` + `heartbeat` | Historical crises, shocks, high-stakes turning points |
| `"warm_uplifting"` | `98 BPM` / F major | `Fmaj7, Cmaj7, Dm7, Bbmaj7` | `harp` + `cello_pad` + `airy_brush` | Breakthroughs, human payoffs, inspiring finales |
| `"rhythmic_poem"` | `108 BPM` / Eb major | `Ebmaj7, Cm7, Abmaj7, Bb6` | `pizzicato` + `upright_bass` + `poetic_groove` | Catchy 2–4 line rhymes/poems & memorable recaps |

---

## 4. `score_spec` JSON Structure

Pass a multi-section `score_spec` with equal-power crossfades across chapters, OR use
single-section shorthand (`{"mood": "playful_anecdote", "bpm": 102, "chords": [...], "energy": 0.7}`),
OR pass `{"chapter_moods": ["playful_anecdote", "curious_explainer", "warm_uplifting"]}`:

```json
{
  "title": "how_upi_works_score",
  "seed": 2026,
  "crossfade_sec": 1.25,
  "reverb_mix": 0.27,
  "lowpass_hz": 6400.0,
  "peak_dbfs": -1.5,
  "sections": [
    {
      "name": "chapter_1_playful_anecdote",
      "mood": "playful_anecdote",
      "start_sec": 0.0,
      "end_sec": 22.0,
      "bpm": 104.0,
      "chords": ["Gmaj7", "Em7", "Cmaj7", "D6"],
      "plucked_instrument": "acoustic_guitar",
      "bass_style": "upright_bass",
      "percussion_style": "cafe_groove",
      "instruments": {
        "plucked_string": true,
        "rhodes": true,
        "bass_pad": true,
        "percussion": true
      },
      "melody_notes": [
        {"beat": 0.0, "note": "B4", "duration_beats": 0.75, "velocity": 0.75},
        {"beat": 1.5, "note": "D5", "duration_beats": 0.75, "velocity": 0.72}
      ],
      "energy": 0.74
    },
    {
      "name": "chapter_2_curious_explainer",
      "mood": "curious_explainer",
      "start_sec": 22.0,
      "end_sec": 48.0,
      "bpm": 96.0
    },
    {
      "name": "chapter_3_warm_uplifting",
      "mood": "warm_uplifting",
      "start_sec": 48.0,
      "end_sec": 66.0,
      "bpm": 98.0
    }
  ]
}
```
