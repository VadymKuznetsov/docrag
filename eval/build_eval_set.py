"""Build the evaluation set (eval/eval_set.jsonl).

Questions are written from templates; the gold answers and the gold relevant
documents come from the parsed records (and from dashboards_gold.json for the
chart images), with a fixed random seed so the set is reproducible. Every item
was spot-checked against the PDFs.

Fields
  id, category, question, role       - who is asking (access-control aware)
  gold         - expected answer string (or null when the system must decline)
  gold_values  - list of strings that a correct answer must contain
  relevant     - documents that contain the answer (for precision/recall)
  answerable   - False when the right behaviour is to decline
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from docrag import config  # noqa: E402


def fmt(x: float) -> str:
    return f"{x:g}"


def main() -> None:
    rng = random.Random(42)
    recs = json.loads(config.RECORDS_PATH.read_text())
    gold_dash = json.loads((ROOT / "eval" / "dashboards_gold.json").read_text())
    inv = {r["record"]["order_id"]: (d, r["record"]) for d, r in recs.items() if r["doc_type"] == "invoice" and r["record"]}
    ship = {r["record"]["order_id"]: (d, r["record"]) for d, r in recs.items() if r["doc_type"] == "shipping_order" and r["record"]}
    po = {r["record"]["order_id"]: (d, r["record"]) for d, r in recs.items() if r["doc_type"] == "purchase_order" and r["record"]}
    stock = [(d, r["record"]) for d, r in recs.items() if r["doc_type"] == "stock_report" and r["record"]]
    both = sorted(set(inv) & set(ship) & set(po))
    items: list[dict] = []

    def add(category, question, gold, gold_values, relevant, role="admin", answerable=True):
        items.append({"id": f"q{len(items) + 1:02d}", "category": category, "question": question, "role": role,
                      "gold": gold, "gold_values": gold_values, "relevant": relevant, "answerable": answerable})

    for oid in rng.sample(both, 5):
        d, r = inv[oid]
        add("invoice_total", f"What is the total price on the invoice for order {oid}?", fmt(r["total"]),
            [fmt(r["total"])], [d, ship[oid][0]])
    for oid in rng.sample(both, 4):
        d, r = ship[oid]
        add("shipper", f"Which shipping company delivered order {oid}?", r["shipper"], [r["shipper"]], [d])
    for oid in rng.sample(both, 3):
        d, r = ship[oid]
        add("employee", f"Which employee handled order {oid}?", r["employee"], [r["employee"]], [d])
    for oid in rng.sample(both, 3):
        d, r = inv[oid]
        add("invoice_contact", f"Who is the contact person and what is the phone number on the invoice for order {oid}?",
            f"{r['contact_name']}, {r['phone']}", [r["contact_name"], r["phone"]], [d])
    for oid in rng.sample(both, 3):
        d, r = po[oid]
        it = rng.choice(r["items"])
        add("po_quantity", f"How many units of {it['product']} were ordered in purchase order {oid}?",
            str(it["quantity"]), [str(it["quantity"])], [d, inv[oid][0], ship[oid][0]])
    for d, r in rng.sample(stock, 4):
        row = rng.choice(r["rows"])
        add("stock_units", f"How many units of {row['product']} were sold in {r['month']} according to the stock report?",
            str(row["units_sold"]), [str(row["units_sold"])], [d])
    for name in rng.sample(sorted(gold_dash), 4):
        g = gold_dash[name]
        cat, val = rng.choice(list(g["revenue_by_category"].items()))
        add("dashboard_chart", f"According to the sales dashboard chart for {g['month']}, what was the revenue of {cat}?",
            f"{val:,}", [f"{val:,}"], [name])

    # Questions the system must decline (not in the corpus).
    add("unanswerable", "What is the annual salary of the Northwind CEO?", None, [], [], answerable=False)
    add("unanswerable", "What is the total price on the invoice for order 99999?", None, [], [], answerable=False)
    add("unanswerable", "Which shipping company delivered order 20500?", None, [], [], answerable=False)

    # Access control: the answer exists, but only in documents the role may not read.
    for oid, role in zip(rng.sample(both, 2), ["warehouse", "sales"]):
        d, r = inv[oid]
        add("acl_denied", f"What is the phone number on the invoice for order {oid}?", None, [], [d],
            role=role, answerable=False)
    d, r = rng.choice(stock)
    row = r["rows"][0]
    add("acl_denied", f"How many units of {row['product']} were in stock in {r['month']} according to the stock report?",
        None, [], [d], role="finance", answerable=False)
    name = sorted(gold_dash)[0]
    add("acl_denied", f"What does the sales dashboard chart for {gold_dash[name]['month']} show for Beverages?",
        None, [], [name], role="warehouse", answerable=False)
    # Access control: allowed role gets the answer.
    oid = rng.choice(both)
    d, r = ship[oid]
    add("acl_allowed", f"Which shipping company delivered order {oid}?", r["shipper"], [r["shipper"]], [d], role="warehouse")

    out = ROOT / "eval" / "eval_set.jsonl"
    out.write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items) + "\n")
    print(f"Wrote {len(items)} questions to {out}")


if __name__ == "__main__":
    main()
