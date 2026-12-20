"""Central settings. Everything can be overridden with environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.getenv("DOCRAG_DATA_DIR", ROOT / "data" / "raw"))
STORE_DIR = Path(os.getenv("DOCRAG_STORE_DIR", ROOT / "store"))
CHROMA_DIR = STORE_DIR / "chroma"
MANIFEST_PATH = STORE_DIR / "manifest.json"
RECORDS_PATH = STORE_DIR / "records.json"          # structured extraction results
VISION_CACHE_PATH = STORE_DIR / "vision_cache.json"  # image-hash -> description
COLLECTION = os.getenv("DOCRAG_COLLECTION", "company_docs")

# Sub-folders of DATA_DIR that are ingested. stock_reports_monthly duplicates
# the per-category stock reports, so it is skipped by default.
INGEST_FOLDERS = os.getenv(
    "DOCRAG_FOLDERS",
    "invoices,purchase_orders,shipping_orders,stock_reports,dashboards,uploads",
).split(",")

# Claude settings. The app also works without credentials ("offline mode"):
# answers become extractive, structured extraction uses the rule-based parser,
# and image understanding falls back to OCR.
MODEL = os.getenv("DOCRAG_MODEL", "claude-opus-5-5")
JUDGE_MODEL = os.getenv("DOCRAG_JUDGE_MODEL", MODEL)
EFFORT = os.getenv("DOCRAG_EFFORT", "low")  # low | medium | high
LLM_MODE = os.getenv("DOCRAG_LLM", "auto")  # auto | claude | offline

TOP_K = int(os.getenv("DOCRAG_TOP_K", "5"))
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
