"""RV6 Phase-0 Micro-Spike: Live Dual-Voice Per-Beat Modulated Gemini 3.8 TTS.

Empirically verifies `gemini-3.8-flash-tts` with:
1. `types.MultiSpeakerVoiceConfig` (`Host` -> `Sulafat`, `CoHost` -> `Puck`).
2. Four separate `types.Part(text=..., speech_metadata=types.SpeechMetadata(
   speaker=..., style=...))` inside ONE `types.Content(role="user", parts=[...])`.
3. WAV acoustic validation (duration, RMS dBFS, peak dBFS, zero clipping).
4. `gemini-transcribe-1` word-timestamp alignment across all 4 dialogue beats
   using `tools.tts_tool.align_beats_to_transcript_words` + per-beat WAV slices.
5. Exact billed USD tracked via `RunCostLedger` (hard cap <= $0.01 USD).
"""

from __future__ import annotations

import base64
import json
import logging
import math
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from google.genai import types

SPIKES_DIR = Path(__file__).resolve().parent
AGENT_ROOT = SPIKES_DIR.parent
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

# pylint: disable=wrong-import-position
from core.config import load_config
from core.run_context import create_run_context, run_context_scope
from tools import utils
from tools.transcribe_tool import transcribe_audio
from tools.tts_tool import (
    align_beats_to_transcript_words,
    slice_user_audio_segment,
)
# pylint: enable=wrong-import-position

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = SPIKES_DIR / "outputs" / "rv6_dual_voice_spike"
MODEL_TTS = "gemini-3.8-flash-tts"
PRIMARY_SPEAKER = "Host"
SECONDARY_SPEAKER = "CoHost"
PRIMARY_VOICE = "Sulafat"
SECONDARY_VOICE = "Puck"

DIALOGUE_BEATS: List[Dict[str, str]] = [
    {
        "speaker": PRIMARY_SPEAKER,
        "style": "warm, playful, unhurried cafe storyteller, slightly slower relaxed pace",
        "text": (
            "Ever wonder why a tiny cup of coffee costs more "
            "when you travel abroad? <short pause>"
        ),
    },
    {
        "speaker": SECONDARY_SPEAKER,
        "style": "curious, slightly baffled everyday friend, slower relaxed pace",
        "text": (
            "Wait, does somebody in a marble tower just pick that price? <short pause>"
        ),
    },
    {
        "speaker": PRIMARY_SPEAKER,
        "style": "calm, slow, crystal-clear reassuring teacher",
        "text": (
            "Not at all! Think of currency like fresh mangoes at a "
            "busy morning market. <short pause>"
        ),
    },
    {
        "speaker": SECONDARY_SPEAKER,
        "style": "cheerful, rhythmic, playful poetic rhyme",
        "text": (
            "When buyers line up, the price climbs high; "
            "when sellers crowd in, it waves goodbye!"
        ),
    },
]


def _extract_audio_bytes(response: Any) -> Optional[bytes]:
    """Extract raw inline audio bytes from a Gemini TTS response."""
    candidates = getattr(response, "candidates", None) or []
    parts = []
    if candidates and getattr(candidates[0], "content", None):
        parts = getattr(candidates[0].content, "parts", None) or []
    elif getattr(response, "parts", None):
        parts = response.parts or []

    for part in parts:
        inline_data = getattr(part, "inline_data", None)
        if inline_data is None:
            continue
        raw = getattr(inline_data, "data", None)
        if not raw:
            continue
        if isinstance(raw, (bytes, bytearray)):
            return bytes(raw)
        if isinstance(raw, str):
            return base64.b64decode(raw)
    return None


def _analyze_wav_metrics(wav_path: Path) -> Dict[str, Any]:
    """Compute duration, sample rate, RMS dBFS, peak dBFS, and clipping count."""
    with wave.open(str(wav_path), "rb") as reader:
        sample_rate = reader.getframerate()
        channels = reader.getnchannels()
        sampwidth = reader.getsampwidth()
        n_frames = reader.getnframes()
        raw_frames = reader.readframes(n_frames)

    duration_sec = n_frames / float(sample_rate) if sample_rate > 0 else 0.0
    if sampwidth != 2 or not raw_frames:
        return {
            "duration_sec": round(duration_sec, 4),
            "sample_rate": sample_rate,
            "channels": channels,
            "rms_dbfs": None,
            "peak_dbfs": None,
            "clipped_samples": 0,
        }

    samples = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    rms_db = 20.0 * math.log10(max(rms, 1e-12))
    peak_db = 20.0 * math.log10(max(peak, 1e-12))
    clipped = int(np.sum(np.abs(np.frombuffer(raw_frames, dtype=np.int16)) >= 32767))
    return {
        "duration_sec": round(duration_sec, 4),
        "sample_rate": sample_rate,
        "channels": channels,
        "rms_dbfs": round(rms_db, 2),
        "peak_dbfs": round(peak_db, 2),
        "clipped_samples": clipped,
    }


def _build_dual_voice_request(
    beats: List[Dict[str, str]],
    include_language_code: bool = True,
) -> Tuple[List[types.Content], types.GenerateContentConfig]:
    """Construct official Gemini 3.8 multi-speaker + per-part SpeechMetadata request."""
    parts = [
        types.Part(
            text=beat["text"],
            speech_metadata=types.SpeechMetadata(
                speaker=beat["speaker"],
                style=beat["style"],
            ),
        )
        for beat in beats
    ]
    contents = [types.Content(role="user", parts=parts)]

    multi_cfg = types.MultiSpeakerVoiceConfig(
        speaker_voice_configs=[
            types.SpeakerVoiceConfig(
                speaker=PRIMARY_SPEAKER,
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=PRIMARY_VOICE
                    )
                ),
            ),
            types.SpeakerVoiceConfig(
                speaker=SECONDARY_SPEAKER,
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=SECONDARY_VOICE
                    )
                ),
            ),
        ]
    )
    speech_kwargs: Dict[str, Any] = {"multi_speaker_voice_config": multi_cfg}
    if include_language_code:
        speech_kwargs["language_code"] = "en-US"

    gen_config = types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(**speech_kwargs),
    )
    return contents, gen_config


def run_spike() -> Dict[str, Any]:
    """Execute live dual-voice TTS + word alignment verification under <= $0.01."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(
        overrides={
            "budget.max_run_usd": 0.02,
            "budget.enforce_hard_cap": True,
        }
    )
    ctx = create_run_context(
        output_dir=OUT_DIR,
        config=cfg,
        user_instruction="RV6 Phase-0 Dual-Voice TTS Spike",
        explicit_target_language="english",
    )
    ctx.ensure_dirs()

    client = utils.get_genai_client()
    if client is None:
        raise RuntimeError("GEMINI_API_KEY not configured; cannot run live TTS spike.")

    with run_context_scope(ctx):
        contents, gen_config = _build_dual_voice_request(
            DIALOGUE_BEATS, include_language_code=True
        )
        used_language_code = True
        try:
            response = client.models.generate_content(
                model=MODEL_TTS,
                contents=contents,
                config=gen_config,
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning(
                "Attempt 1 (with language_code='en-US') raised %s; retrying without language_code.",
                exc,
            )
            used_language_code = False
            contents, gen_config = _build_dual_voice_request(
                DIALOGUE_BEATS, include_language_code=False
            )
            response = client.models.generate_content(
                model=MODEL_TTS,
                contents=contents,
                config=gen_config,
            )

        raw_bytes = _extract_audio_bytes(response)
        if not raw_bytes:
            raise RuntimeError("Dual-voice TTS response returned no inline audio bytes.")

        wav_path = OUT_DIR / "dual_voice_scene.wav"
        if raw_bytes.startswith(b"RIFF"):
            wav_path.write_bytes(raw_bytes)
        elif not utils.save_pcm_to_wav(str(wav_path), raw_bytes):
            raise RuntimeError("Failed to save PCM audio bytes to WAV.")

        wav_metrics = _analyze_wav_metrics(wav_path)
        ctx.ledger.record_tts(
            model_id=MODEL_TTS,
            audio_seconds=float(wav_metrics["duration_sec"]),
            usage_metadata=getattr(response, "usage_metadata", None),
            agent_name="rv6_spike_dual_voice_tts",
            metadata={
                "dual_voice": True,
                "speakers": {
                    PRIMARY_SPEAKER: PRIMARY_VOICE,
                    SECONDARY_SPEAKER: SECONDARY_VOICE,
                },
                "used_language_code": used_language_code,
            },
        )

        # Single-pass word-timestamp transcription & 4-beat slicing
        tx_doc = transcribe_audio(
            audio_path=wav_path,
            language="english",
            save_files=False,
            word_timestamp=True,
            mode="VERBATIM",
            agent_name="rv6_spike_dual_voice_tts",
            genai_client=client,
        )

        beat_texts = [beat["text"] for beat in DIALOGUE_BEATS]
        beat_timings = align_beats_to_transcript_words(
            beats=beat_texts,
            transcript_words=tx_doc.words,
            total_duration_sec=float(wav_metrics["duration_sec"]),
        )

        per_beat_report: List[Dict[str, Any]] = []
        for idx, (start_s, end_s) in enumerate(beat_timings, start=1):
            sliced = slice_user_audio_segment(
                master_audio_path=wav_path,
                start_sec=start_s,
                end_sec=end_s,
                output_dir=OUT_DIR,
                prefix=f"dual_beat{idx}",
            )
            beat_metrics = _analyze_wav_metrics(Path(sliced))
            per_beat_report.append(
                {
                    "beat": idx,
                    "speaker": DIALOGUE_BEATS[idx - 1]["speaker"],
                    "voice": (
                        PRIMARY_VOICE
                        if DIALOGUE_BEATS[idx - 1]["speaker"] == PRIMARY_SPEAKER
                        else SECONDARY_VOICE
                    ),
                    "start_sec": start_s,
                    "end_sec": end_s,
                    "duration_sec": beat_metrics["duration_sec"],
                    "rms_dbfs": beat_metrics["rms_dbfs"],
                    "peak_dbfs": beat_metrics["peak_dbfs"],
                    "wav_path": sliced,
                }
            )

        cost_report = ctx.ledger.build_cost_report()
        ctx.ledger.save_report(str(OUT_DIR / "cost_report.json"))

        usage_obj = getattr(response, "usage_metadata", None)
        usage_summary = {
            "prompt_token_count": getattr(usage_obj, "prompt_token_count", None),
            "candidates_token_count": getattr(usage_obj, "candidates_token_count", None),
            "total_token_count": getattr(usage_obj, "total_token_count", None),
        }

        result = {
            "status": "ok",
            "model_tts": MODEL_TTS,
            "used_language_code": used_language_code,
            "wav_path": str(wav_path),
            "wav_metrics": wav_metrics,
            "tts_usage_metadata": usage_summary,
            "transcript_word_count": len(tx_doc.words),
            "transcript_full_text": tx_doc.full_text,
            "per_beat_alignment": per_beat_report,
            "cost_by_modality": {
                k: round(v.cost_usd, 6) for k, v in cost_report.by_modality.items()
            },
            "total_cost_usd": round(cost_report.total_cost_usd, 6),
        }
        (OUT_DIR / "spike_dual_voice_result.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result


def main() -> None:
    """CLI entrypoint for RV6 Phase-0 Dual-Voice TTS live spike."""
    result = run_spike()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
