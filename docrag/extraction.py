"""Structured extraction and the analytics tables built on top of it.

Two extractors produce the same shape of record:
  * the rule-based parser (parsers.py) for the known layouts of this dataset,
  * Claude structured outputs (``extract_with_claude``) for any other PDF, e.g. a
    layout variant the parser cannot read or a document a user uploads.

``tables()`` turns all records into pandas DataFrames used by the dashboard.
"""
from __future__ import annotations

from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from . import llm


class LineItem(BaseModel):
    product: str
    quantity: Optional[float] = None
    unit_price: Optional[float] = None


class BusinessDocument(BaseModel):
    doc_type: Literal["invoice", "purchase_order", "shipping_order", "stock_report", "sales_dashboard", "other"]
    order_id: Optional[str] = Field(None, description="Order number, e.g. 10248")
    order_date: Optional[str] = Field(None, description="ISO date YYYY-MM-DD")
    customer: Optional[str] = Field(None, description="Customer company or contact name")
    country: Optional[str] = None
    city: Optional[str] = None
    employee: Optional[str] = None
    shipper: Optional[str] = None
    items: list[LineItem] = Field(default_factory=list)
    total: Optional[float] = Field(None, description="Document total as printed")


EXTRACT_SYSTEM = """You extract structured data from business documents.
Copy values exactly as printed. Use null for anything that is not in the document.
If a table is repeated (for example on a second page), list each line item once."""


def extract_with_claude(text: str) -> BusinessDocument:
    return llm.parse(EXTRACT_SYSTEM, f"<document>\n{text}\n</document>", BusinessDocument)


def to_record(doc: BusinessDocument) -> dict:
    """Map Claude's generic schema onto the rule parser's record shape."""
    rec = doc.model_dump()
    rec["items"] = [i for i in rec["items"]]
    if doc.doc_type == "invoice":
        rec.update({"customer_id": None, "contact_name": doc.customer})
    if doc.doc_type == "purchase_order":
        rec["customer_name"] = doc.customer
    if doc.doc_type == "shipping_order":
        rec.update({"customer_name": doc.customer, "ship_country": doc.country, "ship_city": doc.city})
    return rec


def fill_missing_with_claude(index) -> int:
    """Run Claude extraction for every document the rule parser could not read."""
    from .parsers import load_pdf
    from . import config

    n = 0
    for doc_id, entry in index.records.items():
        if entry["record"] is None and entry["doc_type"] not in ("sales_dashboard",):
            pd_ = load_pdf(config.DATA_DIR / entry["source"])
            entry["record"] = to_record(extract_with_claude(pd_.raw_text))
            entry["extracted_by"] = "claude"
            n += 1
    if n:
        index._save()
    return n


# --------------------------------------------------------------------------- analytics
def _category_lookup(stock: pd.DataFrame) -> dict[str, str]:
    cats = dict(zip(stock["product"], stock["category"])) if len(stock) else {}
    trunc = {k[:-2]: v for k, v in cats.items() if k.endswith("..")}

    def lookup(product: str) -> str:
        if product in cats:
            return cats[product]
        for prefix, c in trunc.items():
            if product.startswith(prefix):
                return c
        return "Unknown"

    return lookup


def tables(records: dict) -> dict[str, pd.DataFrame]:
    inv_rows, line_rows, ship_rows, stock_rows = [], [], [], []
    for doc_id, e in records.items():
        r, t = e.get("record"), e["doc_type"]
        if not r:
            continue
        if t == "invoice":
            inv_rows.append({"order_id": r.get("order_id"), "order_date": r.get("order_date"),
                             "customer_id": r.get("customer_id"), "contact": r.get("contact_name"),
                             "city": r.get("city"), "country": r.get("country"), "total": r.get("total"),
                             "doc_id": doc_id})
            for it in r.get("items", []):
                line_rows.append({"order_id": r.get("order_id"), "order_date": r.get("order_date"),
                                  "country": r.get("country"), "customer_id": r.get("customer_id"),
                                  "product": it["product"], "quantity": it.get("quantity"),
                                  "unit_price": it.get("unit_price")})
        elif t == "shipping_order":
            ship_rows.append({"order_id": r.get("order_id"), "customer": r.get("customer_name"),
                              "ship_country": r.get("ship_country"), "region": r.get("ship_region"),
                              "employee": r.get("employee"), "shipper": r.get("shipper"),
                              "order_date": r.get("order_date"), "shipped_date": r.get("shipped_date"),
                              "total": r.get("total"), "doc_id": doc_id})
        elif t == "stock_report":
            for row in r.get("rows", []):
                stock_rows.append({"month": r["month"], **row})

    invoices = pd.DataFrame(inv_rows)
    lines = pd.DataFrame(line_rows)
    shipping = pd.DataFrame(ship_rows)
    stock = pd.DataFrame(stock_rows, columns=["month", "category", "product", "units_sold", "units_in_stock", "unit_price"])
    if len(lines):
        lookup = _category_lookup(stock)
        lines["category"] = lines["product"].map(lookup)
        lines["revenue"] = lines["quantity"] * lines["unit_price"]
        lines["month"] = lines["order_date"].str[:7]
    if len(shipping):
        shipping["month"] = shipping["order_date"].str[:7]
        shipping["days_to_ship"] = (pd.to_datetime(shipping["shipped_date"], errors="coerce")
                                    - pd.to_datetime(shipping["order_date"], errors="coerce")).dt.days
    if len(invoices):
        invoices["month"] = invoices["order_date"].str[:7]
    return {"invoices": invoices, "lines": lines, "shipping": shipping, "stock": stock}
