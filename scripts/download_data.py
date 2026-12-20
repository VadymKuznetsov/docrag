"""Download the "Company Documents" PDF dataset.

The same dataset is published on Kaggle
(https://www.kaggle.com/datasets/ayoubcherguelaine/company-documents-dataset)
and mirrored on Hugging Face (AyoubChLin/CompanyDocuments). This script pulls
it from the Hugging Face mirror because that needs no login; if you prefer
Kaggle, download the zip there and unpack it into data/raw/.

Usage:
    python scripts/download_data.py                # everything (~2.7k PDFs)
    python scripts/download_data.py --limit 200    # first N files of each type
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import urllib.parse
import urllib.request
from pathlib import Path

REPO = "AyoubChLin/CompanyDocuments"
API = f"https://huggingface.co/api/datasets/{REPO}"
RAW = f"https://huggingface.co/datasets/{REPO}/resolve/main/"

# dataset folder -> our folder name
FOLDERS = {
    "invoices/": "invoices",
    "PurchaseOrders/": "purchase_orders",
    "Shipping orders/monthly-Category/": "stock_reports",
    "Shipping orders/monthly/": "stock_reports_monthly",
    "Shipping orders/": "shipping_orders",
}


def target_for(rel: str, out: Path) -> Path | None:
    if not rel.lower().endswith(".pdf"):
        return None
    for prefix, name in FOLDERS.items():  # dict order: most specific first
        if rel.startswith(prefix):
            return out / name / Path(rel).name
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--limit", type=int, default=0, help="max files per folder (0 = all)")
    args = ap.parse_args()
    out = Path(args.out)

    with urllib.request.urlopen(API, timeout=60) as r:
        files = [s["rfilename"] for s in json.load(r)["siblings"]]

    jobs: list[tuple[str, Path]] = []
    per_folder: dict[str, int] = {}
    for rel in sorted(files):
        dst = target_for(rel, out)
        if dst is None:
            continue
        folder = dst.parent.name
        if args.limit and per_folder.get(folder, 0) >= args.limit:
            continue
        per_folder[folder] = per_folder.get(folder, 0) + 1
        jobs.append((rel, dst))

    def fetch(job: tuple[str, Path]) -> None:
        rel, dst = job
        if dst.exists() and dst.stat().st_size > 0:
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = RAW + urllib.parse.quote(rel)
        with urllib.request.urlopen(url, timeout=60) as r:
            dst.write_bytes(r.read())

    with cf.ThreadPoolExecutor(16) as pool:
        list(pool.map(fetch, jobs))
    print(f"Downloaded {len(jobs)} PDFs into {out}: {per_folder}")


if __name__ == "__main__":
    main()
