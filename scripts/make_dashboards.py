"""Create image-only "sales dashboard" PDFs for the multi-modal RAG demo.

The Kaggle dataset contains no charts, so this script derives monthly revenue
per product category from the invoices (category comes from the stock reports)
and renders each month as a bar chart embedded as a picture: the PDF has no
text layer, so the numbers can only be recovered by looking at the image.
The true values are written to eval/dashboards_gold.json for evaluation.

Usage: python scripts/make_dashboards.py [--months 2017-01 2017-02 ...]
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pymupdf  # noqa: E402

from docrag import config  # noqa: E402
from docrag.parsers import load_pdf  # noqa: E402


def category_map(raw: Path) -> dict[str, str]:
    cats = {}
    for p in sorted((raw / "stock_reports").glob("*.pdf")):
        rec = load_pdf(p).record
        if rec:
            for r in rec["rows"]:
                cats[r["product"]] = r["category"]
    return cats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", nargs="*", default=[f"2017-0{i}" for i in range(1, 7)])
    args = ap.parse_args()
    raw = config.DATA_DIR
    cats = category_map(raw)
    rev: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for p in sorted((raw / "invoices").glob("*.pdf")):
        rec = load_pdf(p).record
        if not rec:
            continue
        month = rec["order_date"][:7]
        for it in rec["items"]:
            # stock reports truncate long names with "..", match on prefix
            cat = cats.get(it["product"]) or next(
                (c for name, c in cats.items() if name.endswith("..") and it["product"].startswith(name[:-2])),
                "Other")
            rev[month][cat] += it["quantity"] * it["unit_price"]

    out = raw / "dashboards"
    out.mkdir(parents=True, exist_ok=True)
    gold = {}
    for month in args.months:
        data = {c: round(v) for c, v in sorted(rev[month].items(), key=lambda kv: -kv[1])}
        gold[f"dashboard_{month}"] = {"month": month, "revenue_by_category": data}
        fig, ax = plt.subplots(figsize=(9, 5), dpi=110)
        bars = ax.bar(list(data), list(data.values()), color="#4C78A8")
        ax.bar_label(bars, labels=[f"{v:,}" for v in data.values()], fontsize=10, padding=2)
        ax.set_title(f"Northwind sales dashboard - revenue by category, {month}", fontsize=13)
        ax.set_ylabel("Revenue (USD)")
        ax.spines[["top", "right"]].set_visible(False)
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        doc = pymupdf.open()
        page = doc.new_page(width=842, height=595)
        page.insert_image(page.rect + (20, 20, -20, -20), stream=buf.getvalue())
        doc.save(out / f"dashboard_{month}.pdf")
    gold_path = ROOT / "eval" / "dashboards_gold.json"
    gold_path.write_text(json.dumps(gold, indent=1))
    print(f"Wrote {len(args.months)} dashboards to {out} and gold values to {gold_path}")


if __name__ == "__main__":
    main()
