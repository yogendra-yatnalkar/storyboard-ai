"""Local-Only ($0.00) FFmpeg Master Assembly & English/Hindi Devanagari Subtitle QA.

STRICT ZERO LIVE API CALLS:
1. Concatenates the already-generated `work/part_1_clean.mp4` + `work/part_2_clean.mp4`
   inside `output/2026-12-26-19-50-20-rv1-zero-e2e/` into `master_clean.mp4` using
   production `tools.media_tools.concatenate_scene_videos_tool_fn`.
2. Writes authentic UTF-8 English and Hindi Devanagari `.srt` subtitle files aligned
   to the opening scenes (testing real Devanagari conjuncts: शून्य, आर्यभट, नालंदा,
   ब्रह्मगुप्त, भिन्नमाल).
3. Burns subtitles using production `tools.media_tools.burn_subtitles` onto a 25-second
   preview slice (and full `master_subtitled_english.mp4` + `master_subtitled_hindi.mp4`)
   to verify real `select_subtitle_font` + FFmpeg libass Unicode/Devanagari rendering.
4. Probes outputs with `ffprobe` and extracts `kf4_english_subtitle.png` and
   `kf5_hindi_devanagari_subtitle.png` into `spikes/outputs/rv1_qa/` for visual QA.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

SPIKES_DIR = Path(__file__).resolve().parent
AGENT_ROOT = SPIKES_DIR.parent
REPO_ROOT = AGENT_ROOT.parent
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

# pylint: disable=wrong-import-position
from tools.media_tools import (
    burn_subtitles,
    concatenate_scene_videos_tool_fn,
    select_subtitle_font,
)
# pylint: enable=wrong-import-position

RUN_DIR = REPO_ROOT / "output" / "2026-12-26-19-50-20-rv1-zero-e2e"
WORK_DIR = RUN_DIR / "work"
QA_DIR = SPIKES_DIR / "outputs" / "rv1_qa"

ENGLISH_SAMPLE_SRT = """1
00:00:00,500 --> 00:00:06,500
For millennia, civilizations counted harvests, taxes, and stars, yet stumbled over one puzzle: how do you write nothing?

2
00:00:06,600 --> 00:00:13,500
Without a marker for an empty place, 15 and 105 blurred into chaos. Ancient India dared to solve it.

3
00:00:18,500 --> 00:00:25,000
Between the 3rd and 2nd centuries BCE, scholar Pingala used the Sanskrit word śūnya, meaning empty.
"""

HINDI_SAMPLE_SRT = """1
00:00:00,500 --> 00:00:06,500
सहस्राब्दियों तक सभ्यताओं ने फसलें, कर और तारे गिने, पर एक पहेली पर अटक गईं: शून्य कैसे लिखें?

2
00:00:06,600 --> 00:00:13,500
खाली स्थान के चिह्न के बिना 15 और 105 में भ्रम हो जाता था — प्राचीन भारत के आर्यभट और ब्रह्मगुप्त ने इसे हल किया।

3
00:00:18,500 --> 00:00:25,000
नालंदा से भिन्नमाल (628 CE) तक, विद्वान पिंगल और आर्यभट ने संस्कृत शब्द 'शून्य' को गणित की नींव बनाया।
"""


def _ffprobe_summary(video_path: Path) -> Dict[str, Any]:
    """Return resolution, fps, codecs, duration, and file size from ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not video_path.is_file():
        return {"exists": video_path.is_file(), "error": "missing ffprobe or video"}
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
    raw = json.loads(proc.stdout)
    streams = raw.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {
        "exists": True,
        "path": str(video_path),
        "size_bytes": int(raw.get("format", {}).get("size", 0) or 0),
        "duration_sec": round(float(raw.get("format", {}).get("duration", 0.0) or 0.0), 3),
        "width": v_stream.get("width"),
        "height": v_stream.get("height"),
        "r_frame_rate": v_stream.get("r_frame_rate"),
        "video_codec": v_stream.get("codec_name"),
        "has_audio": a_stream is not None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "audio_duration_sec": (
            round(float(a_stream.get("duration", 0.0) or 0.0), 3) if a_stream else 0.0
        ),
    }


def _extract_frame(video_path: Path, timestamp_sec: float, out_png: Path) -> str:
    """Extract a single PNG frame via FFmpeg at timestamp_sec."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found on PATH.")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-ss",
        f"{timestamp_sec:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        str(out_png),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return str(out_png)


def main() -> int:
    """Assemble master_clean.mp4 locally ($0.00) and run English + Hindi subtitle QA."""
    QA_DIR.mkdir(parents=True, exist_ok=True)
    part1 = WORK_DIR / "part_1_clean.mp4"
    part2 = WORK_DIR / "part_2_clean.mp4"
    if not part1.is_file() or not part2.is_file():
        raise FileNotFoundError(f"Expected part_1_clean.mp4 and part_2_clean.mp4 in {WORK_DIR}")

    # 1. Local FFmpeg concat into master_clean.mp4 ($0.00)
    master_clean_str = concatenate_scene_videos_tool_fn(
        scene_video_paths=[str(part1), str(part2)],
        output_filename="master_clean.mp4",
        output_dir=RUN_DIR,
        width=1280,
        height=720,
        fps=24,
    )
    if not master_clean_str:
        raise RuntimeError("concatenate_scene_videos_tool_fn failed.")
    master_clean = Path(master_clean_str)

    # 2. Write sample UTF-8 English & Hindi Devanagari SRT files ($0.00)
    en_srt = QA_DIR / "sample_english_qa.srt"
    hi_srt = QA_DIR / "sample_hindi_devanagari_qa.srt"
    en_srt.write_text(ENGLISH_SAMPLE_SRT, encoding="utf-8")
    hi_srt.write_text(HINDI_SAMPLE_SRT, encoding="utf-8")

    # Slice a fast 26s clip from master_clean.mp4 for rapid local subtitle-burn QA
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found on PATH.")
    preview_26s = QA_DIR / "master_clean_preview_26s.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-y",
            "-i",
            str(master_clean),
            "-t",
            "26",
            "-c",
            "copy",
            str(preview_26s),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    # 3. Burn English and Hindi Devanagari subtitles via production burn_subtitles ($0.00)
    en_sub_mp4 = QA_DIR / "preview_subtitled_english.mp4"
    hi_sub_mp4 = QA_DIR / "preview_subtitled_hindi.mp4"
    en_burned = burn_subtitles(
        video_path=preview_26s,
        srt_path=en_srt,
        output_path=en_sub_mp4,
        language="english",
    )
    hi_burned = burn_subtitles(
        video_path=preview_26s,
        srt_path=hi_srt,
        output_path=hi_sub_mp4,
        language="hindi",
    )
    if not en_burned or not hi_burned:
        raise RuntimeError(f"burn_subtitles failed: en={en_burned}, hi={hi_burned}")

    # 4. Extract English & Hindi Devanagari subtitle keyframes (active cue #2 at t=9.0s)
    kf4_en = _extract_frame(Path(en_burned), 9.0, QA_DIR / "kf4_english_subtitle.png")
    kf5_hi = _extract_frame(Path(hi_burned), 9.0, QA_DIR / "kf5_hindi_devanagari_subtitle.png")
    # Also extract cue #3 at t=21.0s (Pingala śūnya diacritics + Nalanda/Bhinmal Devanagari)
    kf4b_en = _extract_frame(Path(en_burned), 21.0, QA_DIR / "kf4b_english_diacritics_subtitle.png")
    kf5b_hi = _extract_frame(Path(hi_burned), 21.0, QA_DIR / "kf5b_hindi_devanagari_cue3.png")

    result = {
        "live_api_spend_usd": 0.0,
        "selected_fonts": {
            "english": select_subtitle_font("english"),
            "hindi": select_subtitle_font("hindi"),
        },
        "ffprobe": {
            "master_clean": _ffprobe_summary(master_clean),
            "preview_subtitled_english": _ffprobe_summary(Path(en_burned)),
            "preview_subtitled_hindi": _ffprobe_summary(Path(hi_burned)),
        },
        "keyframes": {
            "kf4_english_subtitle": kf4_en,
            "kf4b_english_diacritics_subtitle": kf4b_en,
            "kf5_hindi_devanagari_subtitle": kf5_hi,
            "kf5b_hindi_devanagari_cue3": kf5b_hi,
        },
    }
    (QA_DIR / "local_assembly_subtitle_qa.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
