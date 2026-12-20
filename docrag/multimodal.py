"""Multi-modal RAG: turn images inside PDFs (charts, scans, figures) into text.

Images are described once and cached by content hash, so a logo that appears in
800 purchase orders costs one call, and re-ingesting never re-describes.

* With Claude: the image is sent to the vision model, which either transcribes
  the data (chart values, tables, text) or answers DECORATIVE for logos/icons.
* Offline: Tesseract OCR (if installed) reads labels and value annotations.
  Images whose OCR text is too short are treated as decorative.
The resulting text is indexed as its own chunk with ``modality=image`` and points
back to the source page, so answers can cite "chart on page 1 of dashboard_X".
"""
from __future__ import annotations

import io
import json
import threading

from . import config, llm
from .parsers import PageImage

_lock = threading.Lock()

VISION_PROMPT = """You are indexing a business document for search.
Look at this image taken from a PDF page.
- If it is a logo, icon, decoration or photo without business data, reply with exactly: DECORATIVE
- Otherwise transcribe everything a person could ask about: the title, axis labels, legend,
  every category with its exact numeric value (as a markdown table), and any other visible text.
  End with one sentence that summarizes the main finding (largest/smallest values, trend).
Use only what is visible in the image; do not guess values that are not printed."""


def _load_cache() -> dict:
    if config.VISION_CACHE_PATH.exists():
        return json.loads(config.VISION_CACHE_PATH.read_text())
    return {}


def _save_cache(cache: dict) -> None:
    config.VISION_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.VISION_CACHE_PATH.write_text(json.dumps(cache, indent=1, ensure_ascii=False))


def _ocr(png: bytes) -> str:
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    try:
        return pytesseract.image_to_string(Image.open(io.BytesIO(png)), config="--psm 11").strip()
    except pytesseract.TesseractNotFoundError:
        return ""


def describe(img: PageImage) -> tuple[str | None, str]:
    """Return (description or None if decorative, method)."""
    with _lock:
        cache = _load_cache()
    hit = cache.get(img.digest)
    # an OCR result is only reused while Claude is unavailable; with Claude the image is re-read
    if hit and not (hit["method"] == "ocr" and llm.available()):
        return hit["text"], hit["method"] + "+cache"

    if llm.available():
        text = llm.complete(
            "You convert images from business PDFs into faithful, searchable text.",
            [llm.image_block(img.png), {"type": "text", "text": VISION_PROMPT}],
            max_tokens=3000,
        )
        method = "claude-vision"
        if text.strip().upper().startswith("DECORATIVE"):
            text = None
    else:
        raw = _ocr(img.png)
        tokens = [t for t in raw.split() if len(t) > 1]
        method = "ocr"
        text = None if len(tokens) < 6 else "Text and values read from a chart image (OCR):\n" + " ".join(raw.split())

    with _lock:
        cache = _load_cache()
        cache[img.digest] = {"text": text, "method": method}
        _save_cache(cache)
    return text, method
