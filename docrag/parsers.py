"""PDF loading and layout-aware parsing for the Company Documents dataset.

Each PDF is turned into a ``ParsedDoc``:
  * ``raw_text``   - text exactly as PyMuPDF extracts it,
  * ``record``     - structured fields (order id, customer, line items, totals ...),
  * ``text``       - a linearized, human readable rendering of the record that is
                     what gets embedded. PDF tables come out of PyMuPDF as one cell
                     per line ("Quantity\nUnit Price\n11\nQueso Cabrales\n12 ..."),
                     which embeds badly; re-assembling rows fixes retrieval quality.

Unknown layouts fall back to ``record=None`` and ``text=raw_text`` so any PDF
collection can be ingested; Claude-based extraction (extraction.py) then fills
the structured fields.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

PAGE_RE = re.compile(r"^Page \d+$")


@dataclass
class PageImage:
    page: int
    xref: int
    width: int
    height: int
    digest: str
    png: bytes = field(repr=False)


@dataclass
class ParsedDoc:
    path: Path
    doc_type: str
    raw_text: str
    text: str
    record: dict | None
    pages: int
    images: list[PageImage]

    @property
    def doc_id(self) -> str:
        return self.path.stem


def _lines(raw: str) -> list[str]:
    out = []
    for ln in raw.splitlines():
        ln = ln.strip()
        if not ln or PAGE_RE.match(ln):
            continue
        out.append(ln)
    return out


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def _after(lines: list[str], key: str) -> str | None:
    """Value for 'Key: value' or 'Key:' followed by value on the next line."""
    for i, ln in enumerate(lines):
        if ln.startswith(key):
            rest = ln[len(key):].strip(" :")
            if rest:
                return rest
            if i + 1 < len(lines):
                return lines[i + 1]
    return None


def detect_type(path: Path, lines: list[str]) -> str:
    head = " ".join(lines[:3]).lower()
    name = path.name.lower()
    if name.startswith("invoice") or head.startswith("invoice"):
        return "invoice"
    if name.startswith("purchase_order") or head.startswith("purchase orders"):
        return "purchase_order"
    if name.startswith("order_") or "shipping details" in " ".join(lines[:4]).lower():
        return "shipping_order"
    if name.startswith("stockreport") or head.startswith("stock report"):
        return "stock_report"
    if name.startswith("dashboard"):
        return "sales_dashboard"
    return "other"


# --------------------------------------------------------------------------- parsers
def parse_invoice(lines: list[str]) -> dict:
    rec = {
        "order_id": _after(lines, "Order ID"),
        "customer_id": _after(lines, "Customer ID"),
        "order_date": _after(lines, "Order Date"),
        "contact_name": _after(lines, "Contact Name"),
        "address": _after(lines, "Address"),
        "city": _after(lines, "City"),
        "postal_code": _after(lines, "Postal Code"),
        "country": _after(lines, "Country"),
        "phone": _after(lines, "Phone"),
        "items": [],
        "total": None,
    }
    start = lines.index("Unit Price") + 1
    end = lines.index("TotalPrice")
    cells = lines[start:end]
    for i in range(0, len(cells) - 3, 4):
        pid, name, qty, price = cells[i : i + 4]
        rec["items"].append(
            {"product_id": pid, "product": name, "quantity": int(_num(qty)), "unit_price": _num(price)}
        )
    rec["total"] = _num(lines[end + 1])
    return rec


def parse_purchase_order(lines: list[str]) -> dict:
    i = lines.index("Customer Name")
    rec = {"order_id": lines[i + 1], "order_date": lines[i + 2], "customer_name": lines[i + 3], "items": []}
    # rows come in groups of 4 after the 'Unit Price:' header; headers can repeat on page breaks
    header = {"Products", "Product ID:", "Product:", "Quantity:", "Unit Price:"}
    cells = [c for c in lines[i + 4 :] if c not in header]
    for j in range(0, len(cells) - 3, 4):
        pid, name, qty, price = cells[j : j + 4]
        rec["items"].append(
            {"product_id": pid, "product": name, "quantity": int(_num(qty)), "unit_price": _num(price)}
        )
    rec["total"] = round(sum(it["quantity"] * it["unit_price"] for it in rec["items"]), 2)
    return rec


def parse_shipping_order(lines: list[str]) -> dict:
    def kv(key):
        for ln in lines:
            if ln.startswith(key + ":"):
                v = ln[len(key) + 1 :].strip()
                if v:
                    return v
        return None

    rec = {
        "order_id": kv("Order ID"),
        "ship_name": kv("Ship Name"),
        "ship_address": kv("Ship Address"),
        "ship_city": kv("Ship City"),
        "ship_region": kv("Ship Region"),
        "ship_postal_code": kv("Ship Postal Code"),
        "ship_country": kv("Ship Country"),
        "customer_id": kv("Customer ID"),
        "customer_name": kv("Customer Name"),
        "employee": kv("Employee Name"),
        "shipper_id": kv("Shipper ID"),
        "shipper": kv("Shipper Name"),
        "order_date": kv("Order Date"),
        "shipped_date": kv("Shipped Date"),
        "items": [],
        "total": None,
    }
    cur: dict | None = None
    for ln in lines:
        if ln.startswith("Product:"):
            cur = {"product": ln.split(":", 1)[1].strip()}
            rec["items"].append(cur)
        elif cur is not None and ln.startswith("Quantity:"):
            cur["quantity"] = int(_num(ln.split(":", 1)[1]))
        elif cur is not None and ln.startswith("Unit Price:"):
            cur["unit_price"] = _num(ln.split(":", 1)[1])
        elif cur is not None and ln.startswith("Total:"):
            cur["line_total"] = _num(ln.split(":", 1)[1])
        elif ln.startswith("Total Price:") and ln.split(":", 1)[1].strip():
            rec["total"] = _num(ln.split(":", 1)[1])
    return rec


def parse_stock_report(lines: list[str]) -> dict:
    month = re.search(r"\d{4}-\d{2}", lines[0]).group(0)
    m = next((re.match(r"Category\s*:\s*(.+)", ln) for ln in lines if re.match(r"Category\s*:", ln)), None)
    category = m.group(1).strip() if m else None
    rec = {"month": month, "category": category, "rows": []}
    if category:  # per-category report: groups of 4 after header
        start = lines.index("Unit Price") + 1
        cells = lines[start:]
        for j in range(0, len(cells) - 3, 4):
            p, sold, stock, price = cells[j : j + 4]
            rec["rows"].append(
                {"category": category, "product": p, "units_sold": int(_num(sold)),
                 "units_in_stock": int(_num(stock)), "unit_price": _num(price)}
            )
    else:  # monthly report: groups of 5 with category first
        start = lines.index("Unit Price") + 1
        cells = lines[start:]
        for j in range(0, len(cells) - 4, 5):
            c, p, sold, stock, price = cells[j : j + 5]
            rec["rows"].append(
                {"category": c, "product": p, "units_sold": int(_num(sold)),
                 "units_in_stock": int(_num(stock)), "unit_price": _num(price)}
            )
    return rec


PARSERS = {
    "invoice": parse_invoice,
    "purchase_order": parse_purchase_order,
    "shipping_order": parse_shipping_order,
    "stock_report": parse_stock_report,
}


# --------------------------------------------------------------------------- rendering
def _items_text(items: list[dict]) -> str:
    rows = []
    for it in items:
        parts = [f"Product: {it.get('product')}"]
        if it.get("product_id"):
            parts.append(f"product id {it['product_id']}")
        parts.append(f"quantity {it.get('quantity')}")
        parts.append(f"unit price {it.get('unit_price')}")
        if it.get("quantity") is not None and it.get("unit_price") is not None:
            parts.append(f"line total {round(it['quantity'] * it['unit_price'], 2)}")
        rows.append("- " + ", ".join(parts))
    return "\n".join(rows)


def render(doc_type: str, rec: dict, doc_id: str) -> str:
    if doc_type == "invoice":
        return (
            f"INVOICE {doc_id} for order {rec['order_id']}, dated {rec['order_date']}.\n"
            f"Customer ID {rec['customer_id']}; contact {rec['contact_name']}; address {rec['address']}, "
            f"{rec['postal_code']} {rec['city']}, {rec['country']}; phone {rec['phone']}.\n"
            f"Line items:\n{_items_text(rec['items'])}\n"
            f"Invoice total price: {rec['total']}"
        )
    if doc_type == "purchase_order":
        return (
            f"PURCHASE ORDER {doc_id} for order {rec['order_id']}, dated {rec['order_date']}, "
            f"customer contact {rec['customer_name']}.\nLine items:\n{_items_text(rec['items'])}\n"
            f"Computed order value: {rec['total']}"
        )
    if doc_type == "shipping_order":
        return (
            f"SHIPPING ORDER {doc_id} for order {rec['order_id']}.\n"
            f"Customer {rec['customer_name']} (ID {rec['customer_id']}). Ship to {rec['ship_name']}, "
            f"{rec['ship_address']}, {rec['ship_postal_code']} {rec['ship_city']}, {rec['ship_country']} "
            f"(region {rec['ship_region']}).\n"
            f"Handled by employee {rec['employee']}. Shipper {rec['shipper']} (shipper ID {rec['shipper_id']}).\n"
            f"Order date {rec['order_date']}, shipped date {rec['shipped_date']}.\n"
            f"Line items:\n{_items_text(rec['items'])}\nShipping order total price: {rec['total']}"
        )
    if doc_type == "stock_report":
        scope = f"category {rec['category']}" if rec["category"] else "all categories"
        rows = "\n".join(
            f"- {r['product']} ({r['category']}): units sold {r['units_sold']}, units in stock "
            f"{r['units_in_stock']}, unit price {r['unit_price']}"
            for r in rec["rows"]
        )
        return f"STOCK REPORT {doc_id} for month {rec['month']}, {scope}.\n{rows}"
    raise ValueError(doc_type)


# --------------------------------------------------------------------------- loading
def _page_images(doc: pymupdf.Document, min_side: int = 64) -> list[PageImage]:
    import hashlib

    imgs = []
    for pno, page in enumerate(doc):
        for im in page.get_images(full=True):
            xref, w, h = im[0], im[2], im[3]
            if min(w, h) < min_side:
                continue
            pix = pymupdf.Pixmap(doc, xref)
            if pix.n - pix.alpha >= 4:  # CMYK -> RGB
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            png = pix.tobytes("png")
            imgs.append(PageImage(pno + 1, xref, w, h, hashlib.sha256(png).hexdigest()[:16], png))
    return imgs


def load_pdf(path: str | Path) -> ParsedDoc:
    path = Path(path)
    with pymupdf.open(path) as doc:
        raw = "\n".join(p.get_text() for p in doc)
        pages = len(doc)
        images = _page_images(doc)
    lines = _lines(raw)
    doc_type = detect_type(path, lines)
    record = None
    text = raw.strip()
    if doc_type in PARSERS:
        try:
            record = PARSERS[doc_type](lines)
            text = render(doc_type, record, path.stem)
        except (ValueError, IndexError, AttributeError, KeyError):
            record = None  # unknown variant of the layout: keep raw text
    return ParsedDoc(path, doc_type, raw, text, record, pages, images)
