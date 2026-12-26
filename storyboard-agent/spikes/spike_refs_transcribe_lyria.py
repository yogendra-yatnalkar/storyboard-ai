"""Experiment 4: Free Contact-Sheet Reference Search, gemini-transcribe-1, and lyria-3.5 Check.

Tests:
1. Free reference search via ddgs (duckduckgo + bing) + Openverse API for
   "Tipu Sultan portrait" and "Srirangapatna Fort" (watermarked stock images ALLOWED!).
2. Stitches top 6 thumbnails into a numbered 3x2 contact sheet and runs ONE
   gemini-4-helium (medium) Vision call to pick the best reference.
3. Slices a tiny 5s audio clip from an existing workspace WAV and tests
   gemini-transcribe-1 with AudioTranscriptionConfig(word_timestamp=True, custom_vocabulary=...).
4. Checks lyria-3.5 availability & request schema under http_options={"api_version": "v1beta"}
   and optionally runs 1 live generation ONLY if remaining budget strictly fits <= $0.45 cap.

Estimated budget: ~$0.01 - $0.09 USD depending on live Lyria headroom.
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
from ddgs import DDGS
from google.genai import types
from PIL import Image, ImageDraw, ImageFont

from _budget import (
    HARD_BUDGET_CAP_USD,
    MODEL_PRICING,
    OUTPUTS_DIR,
    assert_budget_available,
    compute_text_cost_usd,
    extract_usage_dict,
    get_cumulative_usd,
    make_client,
    record_entry,
)

STOCK_DOMAINS = (
    "alamy.com",
    "shutterstock.com",
    "gettyimages.com",
    "istockphoto.com",
    "dreamstime.com",
    "123rf.com",
    "depositphotos.com",
)
EXISTING_AUDIO_PATH = Path(
    r"d:\software-dev\storyboard-ai\output\2026-10-21-16-48-43-mughal-empire-1707-to-1727-epic\audio_1792581791.wav"
)


def _search_ddgs_backend(query: str, backend: str, limit: int = 6) -> List[Dict[str, Any]]:
    """Queries one ddgs image backend safely without filtering out stock/watermarked domains."""
    results: List[Dict[str, Any]] = []
    try:
        raw = DDGS().images(query, backend=backend, max_results=limit)
        for item in raw or []:
            img_url = item.get("image") or ""
            thumb_url = item.get("thumbnail") or img_url
            if not img_url:
                continue
            domain = urlparse(img_url).netloc.lower()
            results.append({
                "engine": f"ddgs:{backend}",
                "title": (item.get("title") or "")[:90],
                "image_url": img_url,
                "thumbnail_url": thumb_url,
                "width": item.get("width"),
                "height": item.get("height"),
                "domain": domain,
                "is_stock_domain": any(sd in domain for sd in STOCK_DOMAINS),
            })
    except Exception as exc:  # pylint: disable=broad-exception-caught
        results.append({"engine": f"ddgs:{backend}", "error": f"{type(exc).__name__}: {exc}"})
    return results


def _search_openverse(query: str, limit: int = 6) -> List[Dict[str, Any]]:
    """Queries the free Openverse REST API (no key required)."""
    results: List[Dict[str, Any]] = []
    try:
        with httpx.Client(timeout=15.0, headers={"User-Agent": "StoryboardAI-Spike/1.0"}) as http_client:
            resp = http_client.get(
                "https://api.openverse.org/v1/images/",
                params={"q": query, "page_size": limit},
            )
            resp.raise_for_status()
            data = resp.json()
        for item in data.get("results", []):
            img_url = item.get("url") or ""
            thumb_url = item.get("thumbnail") or img_url
            if not img_url:
                continue
            domain = urlparse(img_url).netloc.lower()
            results.append({
                "engine": "openverse",
                "title": (item.get("title") or "")[:90],
                "image_url": img_url,
                "thumbnail_url": thumb_url,
                "width": item.get("width"),
                "height": item.get("height"),
                "domain": domain,
                "is_stock_domain": any(sd in domain for sd in STOCK_DOMAINS),
            })
    except Exception as exc:  # pylint: disable=broad-exception-caught
        results.append({"engine": "openverse", "error": f"{type(exc).__name__}: {exc}"})
    return results


def _download_candidate_thumb(candidate: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], Image.Image]]:
    """Downloads a thumbnail (or full image fallback) and checks it is readable & >= 150px."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    for url in (candidate.get("thumbnail_url"), candidate.get("image_url")):
        if not url:
            continue
        try:
            with httpx.Client(timeout=10.0, follow_redirects=True, headers=headers) as http_client:
                resp = http_client.get(url)
                resp.raise_for_status()
                img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                if min(img.size) < 120:
                    continue
                return candidate, img
        except Exception:  # pylint: disable=broad-exception-caught
            continue
    return None


def _build_contact_sheet(
    candidates: List[Dict[str, Any]],
    out_path: Path,
    max_tiles: int = 6,
) -> Tuple[Optional[Path], List[Dict[str, Any]]]:
    """Downloads thumbnails concurrently and stitches a numbered 3x2 contact sheet."""
    valid_candidates = [c for c in candidates if "image_url" in c]
    seen_urls = set()
    deduped: List[Dict[str, Any]] = []
    for cand in valid_candidates:
        if cand["image_url"] not in seen_urls:
            seen_urls.add(cand["image_url"])
            deduped.append(cand)

    # Round-robin across engines so contact sheet shows engine diversity
    by_engine: Dict[str, List[Dict[str, Any]]] = {}
    for cand in deduped:
        by_engine.setdefault(cand["engine"], []).append(cand)
    interleaved: List[Dict[str, Any]] = []
    while any(by_engine.values()):
        for eng in list(by_engine.keys()):
            if by_engine[eng]:
                interleaved.append(by_engine[eng].pop(0))

    downloaded: List[Tuple[Dict[str, Any], Image.Image]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_download_candidate_thumb, c) for c in interleaved[:12]]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                downloaded.append(res)
            if len(downloaded) >= max_tiles:
                break

    if not downloaded:
        return None, []

    tile_w, tile_h = 360, 320
    cols, rows = 3, 2
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (248, 250, 252))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    kept_meta: List[Dict[str, Any]] = []
    for idx, (meta, img) in enumerate(downloaded[:max_tiles], start=1):
        row = (idx - 1) // cols
        col = (idx - 1) % cols
        tile_x, tile_y = col * tile_w, row * tile_h

        # Fit thumbnail cleanly inside tile leaving header bar at top
        thumb = img.copy()
        thumb.thumbnail((tile_w - 20, tile_h - 56), Image.Resampling.LANCZOS)
        thumb_x = tile_x + (tile_w - thumb.width) // 2
        thumb_y = tile_y + 44 + ((tile_h - 54) - thumb.height) // 2
        sheet.paste(thumb, (thumb_x, thumb_y))

        # Clean crisp numbered header bar
        draw.rectangle([tile_x + 4, tile_y + 4, tile_x + tile_w - 4, tile_y + 38], fill=(15, 23, 42))
        tag = f"#{idx} [{meta['engine']}] {img.width}x{img.height}"
        if meta.get("is_stock_domain"):
            tag += " [STOCK-OK]"
        draw.text((tile_x + 12, tile_y + 14), tag[:48], fill=(255, 255, 255), font=font)
        draw.rectangle(
            [tile_x + 2, tile_y + 2, tile_x + tile_w - 2, tile_y + tile_h - 2],
            outline=(203, 213, 225),
            width=2,
        )

        kept_meta.append({
            "index": idx,
            "engine": meta["engine"],
            "domain": meta["domain"],
            "is_stock_domain": meta["is_stock_domain"],
            "title": meta["title"],
            "image_url": meta["image_url"],
            "thumb_size": [img.width, img.height],
        })

    sheet.save(out_path)
    return out_path, kept_meta


def _select_ref_with_helium(client: Any, sheet_path: Path, subject: str) -> Dict[str, Any]:
    """Runs ONE gemini-4-helium (medium) Vision call to pick the best reference tile."""
    assert_budget_available(0.01, "exp4_helium_contact_sheet_select")
    prompt = (
        f"You are selecting the best visual likeness reference photo for '{subject}' "
        "to feed into an illustration model (watermarked stock photos are 100% acceptable "
        "and should NOT be penalized if the subject is clear and authentic!).\n"
        "Inspect tiles #1 through #6 on this contact sheet and return ONLY valid JSON:\n"
        "{\n"
        '  "best_index": <1-6 or null>,\n'
        '  "fallback_index": <1-6 or null>,\n'
        '  "score_1_to_10": <integer>,\n'
        '  "reasoning": "<1-2 concise sentences>",\n'
        '  "refined_query": "<empty string unless none are usable>"\n'
        "}"
    )
    resp = client.models.generate_content(
        model="gemini-4-helium",
        contents=[
            prompt,
            types.Part.from_bytes(data=sheet_path.read_bytes(), mime_type="image/png"),
        ],
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level="medium"),
            response_mime_type="application/json",
            temperature=0.1,
            max_output_tokens=1024,
        ),
    )
    usage = extract_usage_dict(resp.usage_metadata)
    cost_usd = compute_text_cost_usd(
        model="gemini-4-helium",
        prompt_tokens=usage["prompt_token_count"],
        candidates_tokens=usage["candidates_token_count"],
        thoughts_tokens=usage["thoughts_token_count"],
        total_tokens=usage["total_token_count"],
    )
    parsed = json.loads(resp.text or "{}")
    record_entry(
        "exp4_refs_transcribe_lyria",
        "helium_contact_sheet_vision",
        "gemini-4-helium",
        cost_usd,
        {"subject": subject, "usage": usage, "parsed": parsed},
    )
    return {"parsed": parsed, "usage": usage, "cost_usd": round(cost_usd, 6)}


def _test_transcribe_1(client: Any) -> Dict[str, Any]:
    """Slices a 5s WAV from existing workspace audio and tests gemini-transcribe-1."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH.")
    sample_wav = OUTPUTS_DIR / "exp4_sample_5s.wav"
    if EXISTING_AUDIO_PATH.exists():
        cmd = [
            ffmpeg, "-y", "-i", str(EXISTING_AUDIO_PATH),
            "-t", "5", "-ar", "16000", "-ac", "1", str(sample_wav),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        audio_source = str(EXISTING_AUDIO_PATH)
    else:
        # Fallback: 5s synthetic 440Hz tone if workspace audio not present
        cmd = [
            ffmpeg, "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=5",
            "-ar", "16000", "-ac", "1", str(sample_wav),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        audio_source = "synthetic_sine_5s"

    assert_budget_available(0.01, "exp4_gemini_transcribe_1")
    config = types.GenerateContentConfig(
        audio_transcription_config=types.AudioTranscriptionConfig(
            language_codes=["en-US"],
            custom_vocabulary=["Aurangzeb", "Mughal", "Bahadur Shah", "Deccan", "1707"],
            word_timestamp=True,
            mode="VERBATIM",
        ),
    )
    resp = client.models.generate_content(
        model="gemini-transcribe-1",
        contents=[
            types.Part.from_bytes(data=sample_wav.read_bytes(), mime_type="audio/wav"),
        ],
        config=config,
    )
    usage = extract_usage_dict(resp.usage_metadata)
    cost_usd = compute_text_cost_usd(
        model="gemini-transcribe-1",
        prompt_tokens=usage["prompt_token_count"],
        candidates_tokens=usage["candidates_token_count"],
        thoughts_tokens=usage["thoughts_token_count"],
        total_tokens=usage["total_token_count"],
    )
    raw_text = (resp.text or "").strip()
    parts_debug: List[Dict[str, Any]] = []
    words_parsed: List[Dict[str, Any]] = []
    if resp.candidates and resp.candidates[0].content:
        for part in resp.candidates[0].content.parts or []:
            audio_tx = getattr(part, "audio_transcription", None)
            if audio_tx is not None and getattr(audio_tx, "words", None):
                words_parsed.extend(
                    w.model_dump(exclude_none=True) for w in audio_tx.words
                )
            parts_debug.append({
                "has_text": bool(getattr(part, "text", None)),
                "has_audio_transcription": audio_tx is not None,
                "word_count": len(words_parsed),
                "text_preview": (getattr(part, "text", "") or "")[:400],
            })
    record_entry(
        "exp4_refs_transcribe_lyria",
        "gemini_transcribe_1_5s",
        "gemini-transcribe-1",
        cost_usd,
        {"audio_source": audio_source, "usage": usage, "word_count": len(words_parsed)},
    )
    return {
        "audio_source": audio_source,
        "sample_wav": str(sample_wav),
        "usage": usage,
        "cost_usd": round(cost_usd, 6),
        "raw_text_preview": raw_text[:800],
        "words": words_parsed,
        "parts_debug": parts_debug,
    }


def _test_lyria_v1beta(allow_live_generation: bool) -> Dict[str, Any]:
    """Verifies lyria-3.5 on v1beta; runs live generation only if budget headroom permits."""
    v1beta = make_client(api_version="v1beta", timeout_ms=300_000)
    info = v1beta.models.get(model="lyria-3.5")
    token_check = v1beta.models.count_tokens(
        model="lyria-3.5",
        contents="Subtle minimalist acoustic guitar and soft marimba instrumental background music.",
    )
    out: Dict[str, Any] = {
        "v1beta_model_get_ok": True,
        "model_name": info.name,
        "supported_actions": list(info.supported_actions or []),
        "count_tokens_ok": True,
        "prompt_tokens": int(getattr(token_check, "total_tokens", 0) or 0),
        "live_generation_executed": False,
        "cost_usd": 0.0,
    }

    remaining = HARD_BUDGET_CAP_USD - get_cumulative_usd()
    track_cost = MODEL_PRICING["lyria-3.5"]["per_track_usd"]
    if not allow_live_generation or remaining < (track_cost + 0.015):
        out["live_generation_skipped_reason"] = (
            f"Budget conservation: remaining=${remaining:.4f}, track_cost=${track_cost:.2f}"
        )
        return out

    assert_budget_available(track_cost, "exp4_lyria_3_5_live")
    resp = v1beta.models.generate_content(
        model="lyria-3.5",
        contents=(
            "Calm, clean instrumental acoustic guitar and soft plucked strings background music "
            "for an educational whiteboard explainer video, warm, unobtrusive, no vocals."
        ),
    )
    audio_saved: Optional[str] = None
    audio_mime: Optional[str] = None
    audio_bytes_len = 0
    for part in resp.parts or []:
        if getattr(part, "inline_data", None) is not None and part.inline_data.data:
            audio_mime = part.inline_data.mime_type or "audio/mpeg"
            ext = "wav" if "wav" in audio_mime else "mp3"
            out_audio = OUTPUTS_DIR / f"exp4_lyria_3_5_bgm.{ext}"
            out_audio.write_bytes(part.inline_data.data)
            audio_saved = str(out_audio)
            audio_bytes_len = len(part.inline_data.data)
            break

    out["live_generation_executed"] = True
    out["audio_saved"] = audio_saved
    out["audio_mime"] = audio_mime
    out["audio_bytes"] = audio_bytes_len
    out["usage"] = extract_usage_dict(resp.usage_metadata)
    out["cost_usd"] = track_cost
    record_entry(
        "exp4_refs_transcribe_lyria",
        "lyria_3_5_v1beta_live",
        "lyria-3.5",
        track_cost,
        {"audio_saved": audio_saved, "audio_mime": audio_mime, "audio_bytes": audio_bytes_len},
    )
    return out


def main() -> None:
    """Runs Experiment 4 free reference search, Vision selection, transcribe-1, and lyria-3.5."""
    parser = argparse.ArgumentParser(description="Experiment 4: Refs, Transcribe-1, Lyria 3.5.")
    parser.add_argument(
        "--live-lyria",
        action="store_true",
        help="Execute 1 live lyria-3.5 generation if cumulative spend stays strictly <= $0.45.",
    )
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    client = make_client(timeout_ms=120_000)

    # 1. Free multi-engine reference search for both subjects
    ref_results: Dict[str, Any] = {}
    for slug, query in (
        ("tipu_sultan", "Tipu Sultan portrait"),
        ("srirangapatna_fort", "Srirangapatna Fort"),
    ):
        ddg = _search_ddgs_backend(query, "duckduckgo", limit=6)
        bing = _search_ddgs_backend(query, "bing", limit=6)
        openverse = _search_openverse(query, limit=6)
        combined = ddg + bing + openverse
        sheet_path, kept = _build_contact_sheet(
            combined, OUTPUTS_DIR / f"exp4_contact_sheet_{slug}.png", max_tiles=6
        )
        ref_results[slug] = {
            "query": query,
            "counts_by_engine": {
                "ddgs_duckduckgo": len([c for c in ddg if "image_url" in c]),
                "ddgs_bing": len([c for c in bing if "image_url" in c]),
                "openverse": len([c for c in openverse if "image_url" in c]),
            },
            "errors": [c for c in combined if "error" in c],
            "stock_candidates_kept": sum(1 for c in combined if c.get("is_stock_domain")),
            "contact_sheet_path": str(sheet_path) if sheet_path else None,
            "tiles": kept,
        }

    # 2. ONE gemini-4-helium (medium) Vision call on Tipu Sultan contact sheet
    tipu_sheet = Path(ref_results["tipu_sultan"]["contact_sheet_path"])
    vision_selection = _select_ref_with_helium(client, tipu_sheet, "Tipu Sultan portrait")

    # 3. gemini-transcribe-1 on 5s audio slice
    transcribe_res = _test_transcribe_1(client)

    # 4. lyria-3.5 v1beta check (+ optional live call if headroom permits)
    lyria_res = _test_lyria_v1beta(allow_live_generation=args.live_lyria)

    summary = {
        "reference_search": ref_results,
        "vision_selection_tipu": vision_selection,
        "transcribe_1": transcribe_res,
        "lyria_3_5": lyria_res,
        "cumulative_usd": get_cumulative_usd(),
    }
    (OUTPUTS_DIR / "exp4_refs_transcribe_lyria_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
