"""
Local Assets Scanner and Loader Tools.

Provides safe, bounded directory traversal and asset inspection for images,
text/Markdown/JSON notes, native multimodal PDFs, Word (.docx) documents,
audio tracks, and video files.
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

try:
    from google.adk import Context
except ImportError:  # pragma: no cover - fallback for lightweight test envs
    Context = Any  # type: ignore[misc, assignment]

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DOC_EXTENSIONS = {".txt", ".md", ".json"}
PDF_EXTENSIONS = {".pdf"}
DOCX_EXTENSIONS = {".docx"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}

IGNORED_DIR_NAMES = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
}

DEFAULT_MAX_DEPTH = 3
DEFAULT_MAX_FILES = 200

_WIN_PATH_RE = re.compile(r'[a-zA-Z]:[\\/][^ \t\r\n\'"<|?*]+')
_POSIX_PATH_RE = re.compile(r'(?<![\w:/\\])(/[a-zA-Z0-9_\-\./]+)')
_QUOTED_PATH_RE = re.compile(r'["\']([^"\'\r\n]+[\\/][^"\'\r\n]*)["\']')


def _is_within_root(root_real: str, target_path: str) -> bool:
    """Returns True if target_path resolves strictly inside root_real."""
    try:
        target_real = os.path.realpath(target_path)
        return os.path.commonpath([root_real, target_real]) == root_real
    except ValueError:
        return False


def _read_docx_snippet(file_path: str, max_text_chars: int) -> str:
    """Reads a clean text preview from a .docx file using python-docx."""
    try:
        import docx  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise RuntimeError("python-docx is required to inspect .docx files.") from exc

    document = docx.Document(file_path)
    chunks: List[str] = []
    char_total = 0

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        chunks.append(text)
        char_total += len(text) + 1
        if char_total >= max_text_chars:
            break

    if char_total < max_text_chars:
        for table in document.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    chunks.append(row_text)
                    char_total += len(row_text) + 1
                    if char_total >= max_text_chars:
                        break
            if char_total >= max_text_chars:
                break

    return "\n".join(chunks)[:max_text_chars]


def _get_pdf_page_count(file_path: str) -> Optional[int]:
    """Reads PDF page count metadata via PyMuPDF without text-scraping content."""
    try:
        import fitz  # pylint: disable=import-outside-toplevel
    except ImportError:
        return None

    try:
        with fitz.open(file_path) as pdf_doc:
            return len(pdf_doc)
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def extract_folder_paths_from_text(text: str) -> List[str]:
    """Extracts existing directory paths mentioned in user prompt text.

    Handles Windows drive paths (e.g., ``D:\\path\\to\\dir``, ``C:/path``),
    POSIX absolute paths (``/path/to/dir``), and quoted paths (including
    paths containing spaces).
    """
    if not text:
        return []

    found_paths: List[str] = []
    seen_norm: set[str] = set()

    def _add_if_valid_dir(candidate: str) -> None:
        cleaned = candidate.strip().rstrip(".,;!?:")
        if not cleaned or not os.path.isdir(cleaned):
            return
        abs_path = os.path.abspath(cleaned)
        norm_key = os.path.normcase(abs_path)
        if norm_key not in seen_norm:
            seen_norm.add(norm_key)
            found_paths.append(abs_path)

    for match in _QUOTED_PATH_RE.finditer(text):
        _add_if_valid_dir(match.group(1))

    for match in _WIN_PATH_RE.finditer(text):
        _add_if_valid_dir(match.group(0))

    for match in _POSIX_PATH_RE.finditer(text):
        _add_if_valid_dir(match.group(1))

    return found_paths


def _classify_asset_item(filename: str, full_path: str, ext: str, size_bytes: int) -> Dict[str, Any]:
    """Builds a structured inventory metadata entry for one local file."""
    item: Dict[str, Any] = {
        "filename": filename,
        "path": full_path,
        "size_bytes": size_bytes,
        "extension": ext,
    }
    if ext in PDF_EXTENSIONS:
        item["mime_type"] = "application/pdf"
        item["native_multimodal"] = True
    elif ext in DOCX_EXTENSIONS:
        item["mime_type"] = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        item["requires_docx_parse"] = True
    return item


def scan_local_assets_fn(
    folder_path: str,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_files: int = DEFAULT_MAX_FILES,
) -> Dict[str, Any]:
    """Safely scans a local folder with depth, file-count, and symlink bounds."""
    if not folder_path or not os.path.exists(folder_path):
        return {
            "status": "ERROR",
            "error": f"Directory not found: '{folder_path}'",
            "images": [],
            "documents": [],
            "pdfs": [],
            "docx_files": [],
            "audio_files": [],
            "video_files": [],
            "total_count": 0,
        }

    if not os.path.isdir(folder_path):
        return {
            "status": "ERROR",
            "error": f"Path is not a directory: '{folder_path}'",
            "images": [],
            "documents": [],
            "pdfs": [],
            "docx_files": [],
            "audio_files": [],
            "video_files": [],
            "total_count": 0,
        }

    root_abs = os.path.abspath(folder_path)
    root_real = os.path.realpath(root_abs)
    bounded_depth = max(0, int(max_depth))
    bounded_files = max(1, int(max_files))

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "images": [],
        "documents": [],
        "pdfs": [],
        "docx_files": [],
        "audio_files": [],
        "video_files": [],
    }
    seen_files = 0
    truncated = False
    skipped_symlinks = 0

    try:
        for current_root, dirs, files in os.walk(root_abs, followlinks=False):
            rel_path = os.path.relpath(current_root, root_abs)
            depth = 0 if rel_path == "." else rel_path.count(os.sep) + 1

            # Prune symlinks, hidden/ignored directories, and dirs beyond max_depth
            if depth >= bounded_depth:
                dirs[:] = []
            else:
                kept_dirs: List[str] = []
                for dirname in sorted(dirs):
                    if dirname in IGNORED_DIR_NAMES or dirname.startswith("."):
                        continue
                    dir_full = os.path.join(current_root, dirname)
                    if os.path.islink(dir_full) or not _is_within_root(root_real, dir_full):
                        skipped_symlinks += 1
                        continue
                    kept_dirs.append(dirname)
                dirs[:] = kept_dirs

            for filename in sorted(files):
                if filename.startswith("."):
                    continue
                full_path = os.path.abspath(os.path.join(current_root, filename))
                if os.path.islink(full_path) or not _is_within_root(root_real, full_path):
                    skipped_symlinks += 1
                    continue

                if seen_files >= bounded_files:
                    truncated = True
                    break

                seen_files += 1
                ext = os.path.splitext(filename)[1].lower()
                try:
                    size_bytes = os.path.getsize(full_path)
                except OSError:
                    size_bytes = 0

                item = _classify_asset_item(filename, full_path, ext, size_bytes)

                if ext in IMAGE_EXTENSIONS:
                    buckets["images"].append(item)
                elif ext in DOC_EXTENSIONS:
                    buckets["documents"].append(item)
                elif ext in PDF_EXTENSIONS:
                    buckets["documents"].append(item)
                    buckets["pdfs"].append(item)
                elif ext in DOCX_EXTENSIONS:
                    buckets["documents"].append(item)
                    buckets["docx_files"].append(item)
                elif ext in AUDIO_EXTENSIONS:
                    buckets["audio_files"].append(item)
                elif ext in VIDEO_EXTENSIONS:
                    buckets["video_files"].append(item)

            if truncated:
                break

        total_count = (
            len(buckets["images"])
            + len(buckets["documents"])
            + len(buckets["audio_files"])
            + len(buckets["video_files"])
        )
        return {
            "status": "SUCCESS",
            "folder_path": root_abs,
            "images": buckets["images"],
            "documents": buckets["documents"],
            "pdfs": buckets["pdfs"],
            "docx_files": buckets["docx_files"],
            "audio_files": buckets["audio_files"],
            "video_files": buckets["video_files"],
            "image_count": len(buckets["images"]),
            "document_count": len(buckets["documents"]),
            "pdf_count": len(buckets["pdfs"]),
            "docx_count": len(buckets["docx_files"]),
            "audio_count": len(buckets["audio_files"]),
            "video_count": len(buckets["video_files"]),
            "total_count": total_count,
            "truncated": truncated,
            "skipped_symlinks": skipped_symlinks,
        }
    except OSError as exc:
        return {
            "status": "ERROR",
            "error": f"Failed scanning directory '{folder_path}': {exc}",
            "images": [],
            "documents": [],
            "pdfs": [],
            "docx_files": [],
            "audio_files": [],
            "video_files": [],
            "total_count": 0,
        }


def load_local_asset_fn(asset_path: str, max_text_chars: int = 4000) -> Dict[str, Any]:
    """Validates and loads metadata (or safe text preview) for a single local asset.

    PDFs are marked for native multimodal attachment (``application/pdf``) and
    are NOT lossily text-scraped here.
    """
    if not asset_path or not os.path.exists(asset_path):
        return {
            "status": "ERROR",
            "error": f"Asset file not found: '{asset_path}'",
            "path": asset_path,
        }

    if not os.path.isfile(asset_path):
        return {
            "status": "ERROR",
            "error": f"Asset path is not a file: '{asset_path}'",
            "path": asset_path,
        }

    ext = os.path.splitext(asset_path)[1].lower()
    full_path = os.path.abspath(asset_path)
    size_bytes = os.path.getsize(full_path)

    is_pdf = ext in PDF_EXTENSIONS
    is_docx = ext in DOCX_EXTENSIONS
    is_text_doc = ext in DOC_EXTENSIONS

    result: Dict[str, Any] = {
        "status": "SUCCESS",
        "path": full_path,
        "filename": os.path.basename(full_path),
        "extension": ext,
        "size_bytes": size_bytes,
        "is_image": ext in IMAGE_EXTENSIONS,
        "is_document": is_text_doc or is_pdf or is_docx,
        "is_pdf": is_pdf,
        "is_docx": is_docx,
        "is_audio": ext in AUDIO_EXTENSIONS,
        "is_video": ext in VIDEO_EXTENSIONS,
    }

    if is_text_doc:
        try:
            with open(full_path, "r", encoding="utf-8", errors="replace") as handle:
                result["content_snippet"] = handle.read(max_text_chars)
        except OSError as exc:
            result["content_error"] = str(exc)
    elif is_pdf:
        result["mime_type"] = "application/pdf"
        result["native_multimodal"] = True
        result["attach_natively"] = True
        page_count = _get_pdf_page_count(full_path)
        if page_count is not None:
            result["page_count"] = page_count
    elif is_docx:
        result["mime_type"] = (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        try:
            result["content_snippet"] = _read_docx_snippet(full_path, max_text_chars)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            result["content_error"] = str(exc)

    return result


# ---------------------------------------------------------------------------
# ADK Tool Callables
# ---------------------------------------------------------------------------

def scan_local_assets_tool(
    tool_context: Context,
    folder_path: str,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_files: int = DEFAULT_MAX_FILES,
) -> str:
    """Scans a local directory for images, documents (PDF/DOCX/text), audio, and video.

    Stores the bounded inventory in ``tool_context.state['local_assets']``.
    """
    logger.info("Scanning local assets folder: %s", folder_path)
    result = scan_local_assets_fn(folder_path, max_depth=max_depth, max_files=max_files)

    if result.get("status") == "SUCCESS":
        existing = tool_context.state.get("local_assets", {})
        existing[result["folder_path"]] = result
        tool_context.state["local_assets"] = existing
        logger.info(
            "Cataloged %d image(s), %d document(s), %d audio, %d video in %s",
            result["image_count"],
            result["document_count"],
            result["audio_count"],
            result["video_count"],
            result["folder_path"],
        )
    else:
        logger.warning("Local asset scan failed: %s", result.get("error"))

    return json.dumps(result, indent=2)


def load_local_asset_tool(tool_context: Context, asset_path: str) -> str:
    """Validates and loads metadata for a single local asset file from disk."""
    _ = tool_context  # Kept for ADK tool signature compatibility
    logger.info("Loading local asset: %s", asset_path)
    result = load_local_asset_fn(asset_path)
    return json.dumps(result, indent=2)
