# Vision QA, Post-Video SVG Callout & SAM 3 Group Rubric

Inspect every sliced panel via `read_file(MediaResolution="high")` before producing
motion or animations.

## 1. Grid & Sliced Panel Visual QA Checklist
- **Pure Whiteboard Ground**: Background is clean `#FFFFFF` (no gray muddy gradient, no
  vignette, no thick black outer grid border residue).
- **Full-Bleed 16:9 Framing**: Artwork fills the `1280x720` frame naturally without
  sidebars or shrunk boxes.
- **Zero Raster Text**: Verify NO garbled text, random letters, stray numbers, or
  floating watermark strings were baked into the art. If severe baked garble ruins a
  panel, regenerate the grid cleanly (`sb_generate_grid`, dropping external refs if refs
  caused clutter).
- **Color Bible Fidelity**: Accents adhere strictly to the 2 planned selective-color hex
  codes plus black ink on `#FFFFFF`.
- **Safe Zones**:
  - **Top 22% (`y: 0..160`)**: Open clean whitespace reserved for optional post-video
    `<svg>` callout cards/titles.
  - **Bottom 16% (`y: 605..720`)**: Clear of critical focal details so WCAG AAA HarfBuzz
    subtitles never obscure faces or diagrams.

## 2. Post-Video Native 720p `<svg>` Callout Spec
Only add a callout where concise typography genuinely strengthens viewer comprehension
(never force text on every panel).
- Keep headline `<= 5` words (`ALL CAPS` or crisp Title Case) + optional `<= 4` word stat
  subtitle (e.g., `"BRETTON WOODS • 1944"`, `"$35 PER OUNCE GOLD"`).
- Pick exact placement coordinates in verified open whitespace (`top`, `top-left`, or
  `top-right`) so the SVG card never overlaps faces or central objects.
- Always render **post-video** (`sb_render_and_overlay_svg`) so callouts remain
  razor-sharp native `1280x720` vector art, never blurred by `360p` video diffusion.

## 3. Authoring Coarse SAM 3 Semantic Groups (`3–5` Groups)
Pass `semantic_groups` directly to `sb_sam3_segment` (0 LLM calls!):
- Provide **3 to 5** coarse, visually distinct, **non-overlapping** nouns matching major
  drawable elements in the panel (e.g., `["central bank building", "gold bullion bars", "crowd of traders", "world globe"]`).
- **Avoid** micro-parts (`"left eye"`, `"shoe lace"`, `"button"`) or overlapping synonyms
  (`"man"` AND `"person"` AND `"suit"`).
- Order groups roughly back-to-front or main-subject-first so `draw_animation` ink
  strokes reveal the scene like a human whiteboard artist.
