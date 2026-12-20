"""Access-control policy for access-aware RAG.

Every chunk carries boolean metadata ``acl_<role>``. Retrieval adds a metadata
filter for the caller's role *before* similarity search (in Chroma and in BM25),
so documents a role may not read are never scored, never shown to the LLM and
never cited. Filtering after retrieval would leak through rankings and could
starve the context window, so pre-filtering is used.
"""
from __future__ import annotations

ROLES: dict[str, set[str]] = {
    "admin": {"*"},
    # Finance sees billing documents and the sales dashboards.
    "finance": {"invoice", "purchase_order", "sales_dashboard"},
    # Sales sees orders and dashboards, but not invoices or stock levels.
    "sales": {"purchase_order", "shipping_order", "sales_dashboard"},
    # Warehouse sees stock and shipping, but no prices on invoices.
    "warehouse": {"stock_report", "shipping_order"},
}


def allowed(role: str, doc_type: str) -> bool:
    perms = ROLES[role]
    return "*" in perms or doc_type in perms


def acl_metadata(doc_type: str) -> dict[str, bool]:
    return {f"acl_{r}": allowed(r, doc_type) for r in ROLES}


def chroma_filter(role: str, doc_types: list[str] | None = None) -> dict | None:
    clauses = [{f"acl_{role}": True}]
    if doc_types:
        clauses.append({"doc_type": {"$in": list(doc_types)}})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}
