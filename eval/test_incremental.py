"""Demonstrate corpus updates without rebuilding the vector DB (Ninja challenge 1).

Works in a temporary copy so the main index is untouched:
  1. index a starting corpus (40 PDFs)
  2. add 5 PDFs, edit 1 (change its printed total), delete 2
  3. sync again -> only the 6 new/changed documents are embedded, 2 are removed
  4. check that answers reflect the change and the deleted document is gone
  5. compare the cost with a full rebuild of the same final corpus

Usage: python eval/test_incremental.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pymupdf  # noqa: E402

from docrag import config  # noqa: E402
from docrag.index import DocIndex  # noqa: E402
from docrag.parsers import load_pdf  # noqa: E402


def edit_total(path: Path, new_total: str) -> str:
    """Rewrite the printed total of an invoice PDF (simulates a corrected document)."""
    old = str(load_pdf(path).record["total"])
    doc = pymupdf.open(path)
    page = doc[-1]
    for rect in page.search_for(old):
        page.add_redact_annot(rect, text=new_total, fontsize=9)
    page.apply_redactions()
    tmp = path.with_suffix(".tmp.pdf")
    doc.save(tmp)
    doc.close()
    tmp.replace(path)
    return old


def main() -> None:
    src = config.DATA_DIR
    invoices = sorted((src / "invoices").glob("*.pdf"))[:45]
    shipping = sorted((src / "shipping_orders").glob("*.pdf"))[:2]
    work = Path(tempfile.mkdtemp(prefix="docrag_inc_"))
    data, store = work / "data", work / "store"
    (data / "invoices").mkdir(parents=True)
    (data / "shipping_orders").mkdir(parents=True)
    for p in invoices[:38]:
        shutil.copy(p, data / "invoices" / p.name)
    for p in shipping:
        shutil.copy(p, data / "shipping_orders" / p.name)
    folders = ["invoices", "shipping_orders"]
    log = {}

    idx = DocIndex(store_dir=store, collection="inc_test")
    t0 = time.time()
    log["initial_sync"] = idx.sync(data, folders, describe_images=False)
    log["initial_sync"]["seconds"] = round(time.time() - t0, 2)
    log["initial_chunks"] = idx.count()

    # --- corpus changes
    for p in invoices[38:43]:
        shutil.copy(p, data / "invoices" / p.name)                      # 5 new
    edited = data / "invoices" / invoices[0].name
    old_total = edit_total(edited, "9999.99")                          # 1 edited
    deleted = [data / "invoices" / invoices[1].name, data / "shipping_orders" / shipping[0].name]
    for p in deleted:
        p.unlink()                                                     # 2 deleted

    t0 = time.time()
    log["incremental_sync"] = idx.sync(data, folders, describe_images=False)
    log["incremental_sync"]["seconds"] = round(time.time() - t0, 2)
    log["final_chunks"] = idx.count()

    # --- checks
    edited_id = edited.stem
    order_id = edited_id.split("_")[1]
    hits = idx.search(f"total price on the invoice for order {order_id}", k=3)
    top = hits[0].doc
    deleted_ids = {p.stem for p in deleted}
    remaining = {d.metadata["doc_id"] for d in idx.all_chunks()}
    new_ids = {p.stem for p in invoices[38:43]}
    checks = {
        "edited_doc_shows_new_total": top.metadata["doc_id"] == edited_id and "9999.99" in top.page_content,
        "edited_doc_old_total_gone": old_total not in top.page_content,
        "deleted_docs_not_in_index": not (deleted_ids & remaining),
        "new_docs_in_index": new_ids <= remaining,
        "no_duplicate_chunks": idx.count() == len(remaining),
    }
    log["checks"] = checks

    # --- compare with a full rebuild of the final corpus
    full = DocIndex(store_dir=work / "store_full", collection="inc_full")
    t0 = time.time()
    log["full_rebuild"] = full.sync(data, folders, describe_images=False)
    log["full_rebuild"]["seconds"] = round(time.time() - t0, 2)
    log["embedding_savings"] = 1 - log["incremental_sync"]["chunks_embedded"] / log["full_rebuild"]["chunks_embedded"]

    out = ROOT / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "incremental.json").write_text(json.dumps(log, indent=1))
    inc, fr = log["incremental_sync"], log["full_rebuild"]
    md = [
        "# Corpus update without rebuilding the vector DB", "",
        f"Start: {log['initial_sync']['added']} PDFs indexed. Changes: 5 added, 1 edited (total {old_total} -> 9999.99), 2 deleted.", "",
        "| | incremental sync | full rebuild |", "|---|---|---|",
        f"| documents parsed | {inc['added'] + inc['updated']} | {fr['added']} |",
        f"| chunks embedded | {inc['chunks_embedded']} | {fr['chunks_embedded']} |",
        f"| chunks deleted | {inc['chunks_deleted']} | - |",
        f"| unchanged (skipped by hash) | {inc['unchanged']} | - |",
        f"| seconds | {inc['seconds']} | {fr['seconds']} |", "",
        f"Embedding work saved: **{log['embedding_savings']:.0%}**.", "",
        "Checks: " + ", ".join(f"{k} = {'PASS' if v else 'FAIL'}" for k, v in checks.items()), "",
    ]
    (out / "incremental.md").write_text("\n".join(md))
    print("\n".join(md))
    shutil.rmtree(work, ignore_errors=True)
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
