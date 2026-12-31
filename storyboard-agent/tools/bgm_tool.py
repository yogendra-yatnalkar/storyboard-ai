"""Optional Lyria Background Music (BGM) Generation, Reusable Library & Ducking Tool.

Features:
- **BACKLOG-05 Reusable BGM Library** (``assets/bgm_library/library.json``):
  - ``load_bgm_library(library_dir)`` reads and validates reusable tracks on disk
    (interoperable with procedural ``music_primitives.py`` tracks in the same library).
  - ``save_track_to_bgm_library(...)`` persists generated tracks atomically with
    searchable semantic tags & mood metadata.
  - ``choose_matching_library_track(mood_prompt, ...)`` scores candidates
    deterministically at $0.00 via musical token/tag/synonym overlap (with optional
    live LLM rerank hook when explicitly enabled).
  - ``select_or_generate_bgm(...)`` supports ``reuse_or_generate`` (default),
    ``library_only``, and ``always_generate`` modes, returning a typed
    ``BgmSelectionResult`` and auto-saving newly generated Lyria tracks for $0 reuse.
- Supports ``lyria-3.5`` (default, $0.08/track) and ``lyria-4`` ($0.10/req) using
  ``utils.get_genai_client(api_version="v1beta")`` per Phase-0 verification (#9).
- Strictly config-gated by ``cfg.bgm.enabled`` (OFF by default).
- Records cost via ``RunCostLedger.record_bgm(...)`` strictly AFTER verifying a
  valid audio track was generated and saved (blocked/failed calls incur $0.00).
- Mixes looped BGM under narration using FFmpeg ``-stream_loop -1`` and
  ``sidechaincompress`` narration ducking.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from core.config import resolve_project_path
from core.cost_engine import get_current_ledger
from core.manifest import atomic_write_json
from core.model_registry import get_model_registry
from core.run_context import get_current_config, get_current_run_context
from . import utils

logger = logging.getLogger(__name__)

DEFAULT_BGM_LIBRARY_DIR = "assets/bgm_library"

_MIME_TO_EXT = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/ogg": "ogg",
    "audio/flac": "flac",
    "audio/mp4": "m4a",
}

_STOPWORDS: Set[str] = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "audio",
    "background",
    "bgm",
    "by",
    "for",
    "from",
    "in",
    "instrumental",
    "into",
    "is",
    "music",
    "no",
    "of",
    "on",
    "only",
    "or",
    "score",
    "song",
    "soundtrack",
    "strictly",
    "style",
    "the",
    "to",
    "track",
    "video",
    "vocals",
    "with",
}

_SYNONYM_GROUPS: Tuple[Set[str], ...] = (
    {"calm", "serene", "peaceful", "gentle", "soft", "relaxing", "tranquil", "soothing", "ambient"},
    {"playful", "upbeat", "cheerful", "funny", "humorous", "whimsical", "bouncy", "anecdote", "cafe"},
    {"curious", "explainer", "documentary", "educational", "thoughtful", "reflective", "analytical"},
    {"dramatic", "tension", "suspense", "intense", "cinematic", "dark", "serious", "mystery"},
    {"uplifting", "inspiring", "warm", "hopeful", "triumph", "emotional", "heartwarming", "bright"},
    {"rhythmic", "poem", "rhyme", "lyrical", "groove", "melodic"},
    {"devotional", "spiritual", "indian", "classical", "meditative", "sacred", "bhakti"},
    {"flute", "bansuri", "woodwind", "bamboo"},
    {"tanpura", "sitar", "tabla", "drone"},
    {"guitar", "acoustic", "folk", "plucked", "harp", "strings", "pizzicato"},
    {"piano", "rhodes", "keys", "felt", "keyboard"},
    {"cello", "violin", "orchestral", "orchestra", "symphonic", "bass"},
    {"lofi", "chill", "mellow", "cozy", "study"},
    {"electronic", "synth", "synthwave", "cyberpunk", "techno", "edm", "futuristic"},
    {"energetic", "fast", "action", "chase", "driving", "epic", "heroic"},
)

_TOKEN_TO_SYNONYMS: Dict[str, Set[str]] = {}
for _group in _SYNONYM_GROUPS:
    for _word in _group:
        _TOKEN_TO_SYNONYMS.setdefault(_word, set()).update(_group - {_word})


@dataclass
class BgmSelectionResult:
    """Result of selecting a reusable library track or generating Lyria BGM (BACKLOG-05)."""

    audio_path: Optional[str]
    source: str  # "library_reused" | "lyria_generated" | "disabled" | "failed"
    track_id: Optional[str] = None
    reasoning: str = ""
    duration_sec: float = 0.0


def _mime_to_extension(mime_type: Optional[str]) -> str:
    if not mime_type:
        return "mp3"
    cleaned = mime_type.split(";")[0].strip().lower()
    if cleaned in _MIME_TO_EXT:
        return _MIME_TO_EXT[cleaned]
    if "wav" in cleaned:
        return "wav"
    if "ogg" in cleaned:
        return "ogg"
    if "flac" in cleaned:
        return "flac"
    return "mp3"


def _decode_bytes(payload: Any) -> Optional[bytes]:
    if not payload:
        return None
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload)
    if isinstance(payload, str):
        try:
            return base64.b64decode(payload)
        except (ValueError, TypeError):
            return None
    return None


def _tokenize_music_text(text: str) -> Set[str]:
    """Extract normalized lowercase semantic tokens from music prompts, titles, and tags."""
    cleaned = (text or "").lower().replace("lo-fi", "lofi").replace("_", " ").replace("-", " ")
    raw_tokens = re.findall(r"[a-z0-9]+", cleaned)
    return {tok for tok in raw_tokens if len(tok) >= 2 and tok not in _STOPWORDS}


def _slugify(text: str, max_len: int = 44) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "bgm_track").strip().lower()).strip("_")
    return slug[:max_len] or "bgm_track"


def _resolve_bgm_library_path(library_dir: Union[str, Path] = DEFAULT_BGM_LIBRARY_DIR) -> Path:
    return resolve_project_path(library_dir or DEFAULT_BGM_LIBRARY_DIR)


# ---------------------------------------------------------------------------
# BACKLOG-05: Reusable BGM Library & Semantic Selector ($0.00 Reuse)
# ---------------------------------------------------------------------------


def load_bgm_library(library_dir: Union[str, Path] = DEFAULT_BGM_LIBRARY_DIR) -> List[Dict[str, Any]]:
    """Load all valid BGM track entries from ``<library_dir>/library.json`` whose files exist."""
    lib_path = _resolve_bgm_library_path(library_dir)
    manifest_path = lib_path / "library.json"
    if not manifest_path.is_file():
        return []

    try:
        raw_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read BGM library manifest %s: %s", manifest_path, exc)
        return []

    raw_tracks: Sequence[Any]
    if isinstance(raw_data, dict):
        raw_tracks = raw_data.get("tracks") or []
    elif isinstance(raw_data, list):
        raw_tracks = raw_data
    else:
        return []

    tracks: List[Dict[str, Any]] = []
    for item in raw_tracks:
        if not isinstance(item, dict):
            continue
        entry = dict(item)
        cand_path: Optional[Path] = None
        if entry.get("audio_path") and Path(str(entry["audio_path"])).is_file():
            cand_path = Path(str(entry["audio_path"])).resolve()
        elif entry.get("filename"):
            by_name = (lib_path / str(entry["filename"])).resolve()
            if by_name.is_file():
                cand_path = by_name

        if cand_path is None or cand_path.stat().st_size == 0:
            continue

        track_id = str(entry.get("track_id") or entry.get("id") or cand_path.stem)
        entry["track_id"] = track_id
        entry["id"] = str(entry.get("id") or track_id)
        entry["audio_path"] = str(cand_path)
        entry["filename"] = cand_path.name

        raw_tags: List[str] = []
        for field in ("tags", "moods"):
            val = entry.get(field)
            if isinstance(val, list):
                raw_tags.extend(str(t).strip().lower() for t in val if str(t).strip())
        entry["tags"] = sorted(set(raw_tags))
        tracks.append(entry)

    return tracks


def save_track_to_bgm_library(
    audio_path: Union[str, Path],
    title: str,
    mood_prompt: str,
    tags: Optional[List[str]] = None,
    library_dir: Union[str, Path] = DEFAULT_BGM_LIBRARY_DIR,
    model_id: str = "lyria-3.5",
) -> Dict[str, Any]:
    """Persist an audio track into the reusable BGM library and update ``library.json`` atomically."""
    src_path = Path(audio_path)
    if not src_path.is_file() or src_path.stat().st_size == 0:
        raise FileNotFoundError(f"BGM audio file not found or empty: {src_path}")

    lib_path = _resolve_bgm_library_path(library_dir)
    lib_path.mkdir(parents=True, exist_ok=True)

    clean_title = (title or src_path.stem or "BGM Track").strip()
    clean_prompt = (mood_prompt or clean_title).strip()
    short_hash = hashlib.sha256(f"{clean_title}|{clean_prompt}|{model_id}".encode("utf-8")).hexdigest()[:6]
    track_id = f"{_slugify(clean_title, max_len=36)}_{short_hash}"
    ext = src_path.suffix.lstrip(".").lower() or "wav"
    dest_path = (lib_path / f"{track_id}.{ext}").resolve()

    if src_path.resolve() != dest_path:
        shutil.copy2(src_path, dest_path)

    explicit_tags = [str(t).strip().lower() for t in (tags or []) if str(t).strip()]
    inferred_tags = sorted(_tokenize_music_text(f"{clean_title} {clean_prompt}"))
    merged_tags = sorted(set(explicit_tags + inferred_tags))
    duration_sec = round(float(utils.get_audio_duration(dest_path) or 0.0), 4)

    record: Dict[str, Any] = {
        "id": track_id,
        "track_id": track_id,
        "title": clean_title,
        "filename": dest_path.name,
        "audio_path": str(dest_path),
        "mood_prompt": clean_prompt,
        "tags": merged_tags,
        "moods": explicit_tags or merged_tags[:4],
        "model_id": (model_id or "lyria-3.5").strip(),
        "duration_sec": duration_sec,
        "size_bytes": dest_path.stat().st_size,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    manifest_path = lib_path / "library.json"
    existing_manifest: Dict[str, Any] = {}
    existing_tracks: List[Dict[str, Any]] = []
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_manifest = dict(loaded)
                raw_list = loaded.get("tracks") or []
                if isinstance(raw_list, list):
                    existing_tracks = [
                        t
                        for t in raw_list
                        if isinstance(t, dict)
                        and t.get("track_id") != track_id
                        and t.get("id") != track_id
                        and t.get("filename") != dest_path.name
                    ]
        except (OSError, json.JSONDecodeError):
            existing_tracks = []

    existing_tracks.append(record)
    manifest_payload: Dict[str, Any] = {
        "schema_version": str(existing_manifest.get("schema_version") or "1.0"),
        "library_dir": str(lib_path),
        "tracks": existing_tracks,
    }
    for preserved_key in ("sample_rate", "channels", "bit_depth", "cost_usd"):
        if preserved_key in existing_manifest:
            manifest_payload[preserved_key] = existing_manifest[preserved_key]

    atomic_write_json(manifest_path, manifest_payload)
    logger.info("Saved BGM track '%s' (%s, %.2fs) to %s", clean_title, track_id, duration_sec, dest_path)
    return record


def _score_library_track(query_tokens: Set[str], track: Dict[str, Any]) -> Tuple[float, List[str]]:
    """Compute deterministic semantic similarity in [0.0, 1.0] between query and track."""
    if not query_tokens:
        return 0.0, []

    tag_text = " ".join(str(t) for t in (track.get("tags") or []) + (track.get("moods") or []))
    meta_text = f"{track.get('title', '')} {track.get('mood_prompt', '')} {tag_text}"
    track_tokens = _tokenize_music_text(meta_text)
    if not track_tokens:
        return 0.0, []

    direct_hits = query_tokens & track_tokens
    expanded_query: Set[str] = set()
    for tok in query_tokens:
        expanded_query.update(_TOKEN_TO_SYNONYMS.get(tok, set()))
    synonym_hits = (expanded_query - direct_hits) & track_tokens

    effective_matches = float(len(direct_hits)) + 0.65 * float(len(synonym_hits))
    query_recall = min(1.0, effective_matches / float(max(1, len(query_tokens))))
    union_len = len(query_tokens | track_tokens)
    jaccard = float(len(direct_hits)) / float(max(1, union_len))

    # Boost exact tag hits slightly to prefer explicitly tagged tracks over incidental words.
    tag_tokens = _tokenize_music_text(tag_text)
    tag_recall = float(len(query_tokens & tag_tokens)) / float(max(1, len(query_tokens)))

    score = min(1.0, 0.65 * query_recall + 0.20 * tag_recall + 0.15 * jaccard)
    matched_terms = sorted(direct_hits | synonym_hits)
    return score, matched_terms


def _llm_rerank_library_candidates(
    mood_prompt: str,
    candidates: List[Tuple[float, Dict[str, Any]]],
    genai_client: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Optional live LLM tie-breaker hook over top deterministic BGM library candidates."""
    client = genai_client or utils.get_genai_client()
    if client is None or not candidates:
        return None
    try:
        cfg = get_current_config()
        model_id = cfg.models.subagent
        lines = [
            f"{idx}. id={trk.get('track_id')} | title={trk.get('title')} | "
            f"tags={','.join(trk.get('tags') or [])} | mood={trk.get('mood_prompt', '')}"
            for idx, (_, trk) in enumerate(candidates, start=1)
        ]
        prompt = (
            f"Target BGM mood: {mood_prompt}\n"
            "Pick the best matching existing track number (1..N) or reply NONE if none fit:\n"
            + "\n".join(lines)
            + "\nReply ONLY with the integer number or NONE."
        )
        resp = client.models.generate_content(model=model_id, contents=prompt)
        text = (getattr(resp, "text", None) or "").strip().upper()
        if "NONE" in text:
            return None
        match = re.search(r"\b(\d+)\b", text)
        if match:
            choice = int(match.group(1))
            if 1 <= choice <= len(candidates):
                return candidates[choice - 1][1]
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.debug("Optional LLM BGM rerank skipped: %s", exc)
    return None


def choose_matching_library_track(
    mood_prompt: str,
    library_dir: Union[str, Path] = DEFAULT_BGM_LIBRARY_DIR,
    min_score: float = 0.35,
    *,
    use_llm_rerank: bool = False,
    genai_client: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Find the best matching reusable track in ``library_dir`` at $0.00 cost.

    Scores all valid library tracks deterministically via normalized token, tag,
    and musical-synonym overlap. Returns the winning track dict (annotated with
    ``match_score`` and ``matched_terms``) when ``score >= min_score``, else ``None``.
    """
    query_tokens = _tokenize_music_text(mood_prompt)
    if not query_tokens:
        return None

    tracks = load_bgm_library(library_dir)
    if not tracks:
        return None

    scored: List[Tuple[float, List[str], Dict[str, Any]]] = []
    for track in tracks:
        score, matched = _score_library_track(query_tokens, track)
        if score >= float(min_score):
            scored.append((score, matched, track))

    if not scored:
        return None

    scored.sort(key=lambda item: (item[0], len(item[1]), item[2].get("duration_sec", 0.0)), reverse=True)

    if use_llm_rerank and len(scored) > 1:
        top_candidates = [(score_val, trk) for score_val, _, trk in scored[:5]]
        picked = _llm_rerank_library_candidates(mood_prompt, top_candidates, genai_client=genai_client)
        if picked is not None:
            for score_val, matched, trk in scored:
                if trk.get("track_id") == picked.get("track_id"):
                    chosen = dict(trk)
                    chosen["match_score"] = round(score_val, 4)
                    chosen["matched_terms"] = matched
                    return chosen

    best_score, best_matched, best_track = scored[0]
    chosen = dict(best_track)
    chosen["match_score"] = round(best_score, 4)
    chosen["matched_terms"] = best_matched
    return chosen


def select_or_generate_bgm(
    mood_prompt: str,
    output_dir: Union[str, Path],
    library_dir: Union[str, Path] = DEFAULT_BGM_LIBRARY_DIR,
    library_mode: str = "reuse_or_generate",
    force_enable: bool = False,
    agent_name: str = "bgm_tool",
    *,
    model_id: Optional[str] = None,
    title: Optional[str] = None,
    tags: Optional[List[str]] = None,
    min_score: float = 0.35,
    genai_client: Optional[Any] = None,
) -> BgmSelectionResult:
    """Select a matching reusable BGM library track ($0.00) or generate via Lyria (BACKLOG-05).

    Modes:
    - ``"reuse_or_generate"``: search ``library_dir`` first; reuse on hit ($0.00),
      otherwise call Lyria and auto-save the generated track into ``library_dir``.
    - ``"library_only"``: reuse from ``library_dir`` only (never calls Lyria API).
    - ``"always_generate"``: bypass library lookup, call Lyria, and save to library.
    """
    cfg = get_current_config()
    if not cfg.bgm.enabled and not force_enable:
        return BgmSelectionResult(
            audio_path=None,
            source="disabled",
            track_id=None,
            reasoning="BGM disabled in config (bgm.enabled=False).",
            duration_sec=0.0,
        )

    clean_prompt = (mood_prompt or "").strip()
    if not clean_prompt:
        return BgmSelectionResult(
            audio_path=None,
            source="failed",
            track_id=None,
            reasoning="Empty mood_prompt provided to select_or_generate_bgm.",
            duration_sec=0.0,
        )

    eff_mode = (library_mode or getattr(cfg.bgm, "library_mode", "reuse_or_generate") or "reuse_or_generate").strip()
    eff_mode = eff_mode.lower()
    if eff_mode not in ("reuse_or_generate", "library_only", "always_generate"):
        eff_mode = "reuse_or_generate"

    eff_lib_dir = library_dir or getattr(cfg.bgm, "music_library_dir", DEFAULT_BGM_LIBRARY_DIR)

    if eff_mode in ("reuse_or_generate", "library_only"):
        matched = choose_matching_library_track(
            mood_prompt=clean_prompt,
            library_dir=eff_lib_dir,
            min_score=min_score,
        )
        if matched is not None and matched.get("audio_path") and os.path.isfile(str(matched["audio_path"])):
            dur = float(matched.get("duration_sec") or utils.get_audio_duration(matched["audio_path"]) or 0.0)
            score_val = float(matched.get("match_score", 0.0))
            return BgmSelectionResult(
                audio_path=os.path.abspath(str(matched["audio_path"])),
                source="library_reused",
                track_id=str(matched.get("track_id") or matched.get("id") or ""),
                reasoning=(
                    f"Reused BGM library track '{matched.get('title')}' "
                    f"(score={score_val:.2f}, terms={matched.get('matched_terms', [])})."
                ),
                duration_sec=round(dur, 4),
            )
        if eff_mode == "library_only":
            return BgmSelectionResult(
                audio_path=None,
                source="failed",
                track_id=None,
                reasoning=f"No BGM track matched '{clean_prompt}' in library (library_mode=library_only).",
                duration_sec=0.0,
            )

    eff_model = (model_id or cfg.models.bgm or "lyria-3.5").strip()
    generated_path = generate_bgm_track(
        prompt=clean_prompt,
        model_id=eff_model,
        output_dir=output_dir,
        force_enable=True,
        agent_name=agent_name,
        genai_client=genai_client,
    )
    if not generated_path or not os.path.isfile(generated_path):
        return BgmSelectionResult(
            audio_path=None,
            source="failed",
            track_id=None,
            reasoning=f"Lyria BGM generation failed or returned no audio ({eff_model}).",
            duration_sec=0.0,
        )

    eff_title = (title or " ".join(clean_prompt.split()[:6]) or "Lyria BGM").strip()
    saved_entry = save_track_to_bgm_library(
        audio_path=generated_path,
        title=eff_title,
        mood_prompt=clean_prompt,
        tags=tags,
        library_dir=eff_lib_dir,
        model_id=eff_model,
    )
    return BgmSelectionResult(
        audio_path=os.path.abspath(generated_path),
        source="lyria_generated",
        track_id=saved_entry["track_id"],
        reasoning=f"Generated new {eff_model} track and archived to BGM library ({saved_entry['track_id']}).",
        duration_sec=float(saved_entry.get("duration_sec") or 0.0),
    )


def extract_lyria_audio_payload(response: Any) -> Tuple[Optional[bytes], str]:
    """Extract ``(audio_bytes, mime_type)`` from GenerateContent or Interactions responses."""
    # Path 1: GenerateContent response (resp.parts or resp.candidates[0].content.parts)
    parts = list(getattr(response, "parts", None) or [])
    if not parts:
        candidates = getattr(response, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None):
            parts = list(getattr(candidates[0].content, "parts", None) or [])

    for part in parts:
        inline_data = getattr(part, "inline_data", None)
        if inline_data is not None:
            raw = _decode_bytes(getattr(inline_data, "data", None))
            if raw:
                mime = getattr(inline_data, "mime_type", None) or (
                    "audio/wav" if raw.startswith(b"RIFF") else "audio/mpeg"
                )
                return raw, str(mime)

    # Path 2: Interactions API response (resp.outputs with audio item)
    outputs = getattr(response, "outputs", None) or []
    for item in outputs:
        if isinstance(item, dict):
            item_type = str(item.get("type", "")).lower()
            raw_val = item.get("data") or item.get("audio") or item.get("bytes")
            mime = item.get("mime_type") or item.get("mimeType")
        else:
            item_type = str(getattr(item, "type", "")).lower()
            raw_val = (
                getattr(item, "data", None)
                or getattr(item, "audio", None)
                or getattr(item, "bytes", None)
            )
            mime = getattr(item, "mime_type", None) or getattr(item, "mimeType", None)

        if raw_val and (not item_type or "audio" in item_type or "media" in item_type):
            raw = _decode_bytes(raw_val)
            if raw:
                eff_mime = mime or ("audio/wav" if raw.startswith(b"RIFF") else "audio/mpeg")
                return raw, str(eff_mime)

    return None, "audio/mpeg"


def generate_bgm_track(
    prompt: str,
    mood: Optional[str] = None,
    model_id: Optional[str] = None,
    output_dir: Optional[Union[str, Path]] = None,
    prefix: str = "bgm_lyria",
    force_enable: bool = False,
    use_interactions: bool = False,
    agent_name: Optional[str] = None,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    genai_client: Optional[Any] = None,
) -> Optional[str]:
    """Generate an instrumental Lyria BGM track when ``cfg.bgm.enabled`` is True.

    Returns the absolute path to the saved track in ``work/``, or ``None`` if
    BGM is disabled, blocked, or generation fails (recording $0.00 on failure).
    """
    cfg = get_current_config()
    ctx = get_current_run_context()
    if not cfg.bgm.enabled and not force_enable:
        logger.debug("Lyria BGM disabled in config (bgm.enabled=False); skipping.")
        return None

    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        logger.warning("Empty BGM prompt provided; skipping Lyria generation.")
        return None

    eff_model = (model_id or cfg.models.bgm or "lyria-3.5").strip()
    registry = ctx.model_registry if ctx is not None else get_model_registry()
    api_version = registry.get_api_version(eff_model) or "v1beta"

    active_client = genai_client or utils.get_genai_client(api_version=api_version)
    if active_client is None:
        logger.error("GEMINI_API_KEY not configured; cannot generate Lyria BGM.")
        return None

    clean_mood = (mood or "").strip()
    low_prompt = clean_prompt.lower()
    has_no_vocals = ("no vocal" in low_prompt) or ("instrumental" in low_prompt)
    prefix_instr = "" if has_no_vocals else "Instrumental background music only (strictly no vocals or singing). "
    mood_clause = f"Mood: {clean_mood}. " if clean_mood else ""
    full_prompt = f"{prefix_instr}{mood_clause}{clean_prompt}"

    try:
        if use_interactions:
            response = active_client.interactions.create(
                model=eff_model,
                input=full_prompt,
                response_format={"type": "audio"},
            )
        else:
            response = active_client.models.generate_content(
                model=eff_model,
                contents=full_prompt,
            )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.error("Lyria BGM generation failed (%s): %s", eff_model, exc)
        return None

    audio_bytes, mime_type = extract_lyria_audio_payload(response)
    if not audio_bytes:
        logger.warning("Lyria response (%s) returned no audio payload; skipping cost.", eff_model)
        return None

    ext = _mime_to_extension(mime_type)
    out_path = utils.unique_artifact_path(
        prefix=prefix,
        ext=ext,
        output_dir=output_dir,
        use_work_dir=(output_dir is None),
    )

    with open(out_path, "wb") as fp:
        fp.write(audio_bytes)

    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        logger.error("Lyria BGM file write produced an empty file at %s.", out_path)
        return None

    # Record cost strictly AFTER verifying non-empty audio output on disk.
    ledger = get_current_ledger()
    if ledger is not None:
        ledger.record_bgm(
            model_id=eff_model,
            tracks=1,
            succeeded=True,
            agent_name=agent_name,
            scene_id=scene_id,
            subscene_id=subscene_id,
            metadata={
                "api_version": api_version,
                "mime_type": mime_type,
                "bytes": len(audio_bytes),
                "output_path": out_path,
            },
        )

    logger.info("Lyria BGM generated (%s | %s | %d bytes): %s", eff_model, mime_type, len(audio_bytes), out_path)
    return os.path.abspath(out_path)


# Alias for tool naming consistency across storyboard-agent/tools
generate_bgm_tool_fn = generate_bgm_track


def mix_bgm_with_narration(
    video_path: Union[str, Path],
    bgm_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    ducking_db: Optional[float] = None,
    fade_out_sec: float = 2.0,
) -> Optional[str]:
    """Loop BGM cleanly under video narration using FFmpeg ``sidechaincompress`` ducking.

    - Uses ``-stream_loop -1`` so short BGM tracks loop seamlessly over long videos.
    - When ``ducking_db`` is ``None``, automatically uses ``cfg.bgm.duck_volume_db``
      (default ``-22.0 dB``).
    - When ``video_path`` has narration audio, ducks BGM by ``ducking_db`` base gain
      plus narration-triggered ``sidechaincompress`` so speech always stays crisp.
    - When ``video_path`` is silent, mixes the trimmed, attenuated BGM cleanly.
    """
    vid_str = str(video_path)
    bgm_str = str(bgm_path)
    if not os.path.isfile(vid_str):
        logger.error("BGM mix error: video not found at %s", vid_str)
        return None
    if not os.path.isfile(bgm_str):
        logger.error("BGM mix error: BGM track not found at %s", bgm_str)
        return None

    cfg = get_current_config()
    eff_ducking_db = (
        float(ducking_db)
        if ducking_db is not None
        else float(getattr(cfg.bgm, "duck_volume_db", -22.0))
    )

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_out = os.path.abspath(str(target))
    else:
        resolved_out = utils.unique_artifact_path(prefix="bgm_mixed", ext="mp4", use_work_dir=True)

    # Guard against FFmpeg in-place overwrite when output_path == video_path
    same_path = os.path.abspath(vid_str) == resolved_out
    render_path = (
        utils.unique_artifact_path(
            prefix="bgm_mix_tmp",
            ext="mp4",
            output_dir=os.path.dirname(resolved_out),
        )
        if same_path
        else resolved_out
    )

    video_dur = utils.get_video_duration(vid_str)
    has_narration = utils.has_audio_stream(vid_str)
    clamped_db = min(0.0, max(-60.0, eff_ducking_db))

    # Step 1: Loop BGM seamlessly to exact video duration using single-input
    # `-stream_loop -1` (immune to FFmpeg 6.0 multi-input stream_loop exit hangs
    # and avoids in-memory `aloop` RAM buffering on long tracks).
    looped_bgm = utils.unique_artifact_path(
        prefix="bgm_looped_tmp",
        ext="wav",
        output_dir=os.path.dirname(resolved_out),
    )
    loop_cmd = ["ffmpeg", "-nostdin", "-y", "-stream_loop", "-1", "-i", bgm_str]
    if video_dur > 0.0:
        loop_cmd.extend(["-t", f"{video_dur:.3f}"])
    loop_cmd.extend(["-vn", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", looped_bgm])

    bgm_chain_parts = [
        "[1:a]aresample=44100",
        "aformat=sample_fmts=fltp:channel_layouts=stereo",
        f"volume={clamped_db:.1f}dB",
    ]
    eff_fade = min(max(0.0, float(fade_out_sec)), max(0.0, video_dur * 0.4))
    if video_dur > 0.5 and eff_fade > 0.1:
        fade_start = max(0.0, video_dur - eff_fade)
        bgm_chain_parts.append(f"afade=t=out:st={fade_start:.3f}:d={eff_fade:.3f}")

    if has_narration:
        filter_complex = (
            "[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,asplit=2[narr][sc];"
            f"{','.join(bgm_chain_parts)}[bgm_lvl];"
            "[bgm_lvl][sc]sidechaincompress=threshold=0.02:ratio=6:attack=50:release=400[bgm_duck];"
            "[narr][bgm_duck]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
        )
    else:
        filter_complex = f"{','.join(bgm_chain_parts)}[aout]"

    mix_cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-i",
        vid_str,
        "-i",
        looped_bgm,
        "-filter_complex",
        filter_complex,
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        render_path,
    ]

    try:
        subprocess.run(loop_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        subprocess.run(mix_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        stderr_msg = getattr(exc, "stderr", str(exc))
        logger.error("FFmpeg BGM mix failed: %s", stderr_msg)
        if same_path and os.path.exists(render_path):
            try:
                os.remove(render_path)
            except OSError:
                pass
        return None
    finally:
        if os.path.exists(looped_bgm):
            try:
                os.remove(looped_bgm)
            except OSError:
                pass

    if same_path:
        os.replace(render_path, resolved_out)

    if os.path.exists(resolved_out) and os.path.getsize(resolved_out) > 0:
        logger.info("BGM mix SUCCESS (ducking=%.1fdB): %s", clamped_db, resolved_out)
        return resolved_out
    return None


__all__ = [
    "BgmSelectionResult",
    "DEFAULT_BGM_LIBRARY_DIR",
    "choose_matching_library_track",
    "extract_lyria_audio_payload",
    "generate_bgm_tool_fn",
    "generate_bgm_track",
    "load_bgm_library",
    "mix_bgm_with_narration",
    "save_track_to_bgm_library",
    "select_or_generate_bgm",
]
