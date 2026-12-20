"""Charts and graphs (Plotly + NetworkX) on top of the extracted tables."""
from __future__ import annotations

import itertools
import re
from collections import Counter
from typing import Literal, Optional

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pydantic import BaseModel, Field

from . import llm

PALETTE = px.colors.qualitative.Safe
TEMPLATE = "plotly_white"


def _style(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(template=TEMPLATE, title=title, margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(size=13), legend_title_text="")
    return fig


# --------------------------------------------------------------------------- fixed charts
def pie_revenue_by_category(lines: pd.DataFrame) -> go.Figure:
    d = lines.groupby("category", as_index=False)["revenue"].sum().sort_values("revenue", ascending=False)
    fig = px.pie(d, names="category", values="revenue", hole=0.45, color_discrete_sequence=PALETTE)
    fig.update_traces(textinfo="percent+label", sort=False)
    return _style(fig, "Revenue share by product category (invoices)")


def bar_revenue_by_country(lines: pd.DataFrame, top: int = 15) -> go.Figure:
    d = lines.groupby("country", as_index=False)["revenue"].sum().nlargest(top, "revenue")
    fig = px.bar(d.sort_values("revenue"), x="revenue", y="country", orientation="h",
                 color_discrete_sequence=[PALETTE[0]], text_auto=".3s")
    fig.update_layout(xaxis_title="Revenue (USD)", yaxis_title="")
    return _style(fig, f"Top {top} countries by invoiced revenue")


def line_monthly_revenue(lines: pd.DataFrame) -> go.Figure:
    d = lines.groupby(["month", "category"], as_index=False)["revenue"].sum()
    fig = px.area(d, x="month", y="revenue", color="category", color_discrete_sequence=PALETTE)
    fig.update_layout(xaxis_title="", yaxis_title="Revenue (USD)")
    return _style(fig, "Monthly revenue by category")


def sankey_fulfilment(shipping: pd.DataFrame) -> go.Figure:
    """Employee -> shipper -> destination region, weighted by number of orders."""
    a = shipping.groupby(["employee", "shipper"]).size().reset_index(name="n")
    b = shipping.groupby(["shipper", "region"]).size().reset_index(name="n")
    labels = list(dict.fromkeys(list(a["employee"]) + list(a["shipper"]) + list(b["region"])))
    idx = {l: i for i, l in enumerate(labels)}
    src = [idx[x] for x in a["employee"]] + [idx[x] for x in b["shipper"]]
    tgt = [idx[x] for x in a["shipper"]] + [idx[x] for x in b["region"]]
    val = list(a["n"]) + list(b["n"])
    fig = go.Figure(go.Sankey(node=dict(label=labels, pad=12, thickness=14, color="#4C78A8"),
                              link=dict(source=src, target=tgt, value=val, color="rgba(76,120,168,0.25)")))
    return _style(fig, "Order fulfilment flow: employee → shipper → destination region")


def cooccurrence_graph(lines: pd.DataFrame, top_products: int = 25, min_orders: int = 4) -> nx.Graph:
    """Products bought together in the same order (edge weight = shared orders)."""
    top = lines.groupby("product")["revenue"].sum().nlargest(top_products).index
    sub = lines[lines["product"].isin(top)]
    pairs: Counter = Counter()
    for _, grp in sub.groupby("order_id"):
        for a, b in itertools.combinations(sorted(set(grp["product"])), 2):
            pairs[(a, b)] += 1
    g = nx.Graph()
    cat = dict(zip(lines["product"], lines["category"]))
    rev = lines.groupby("product")["revenue"].sum()
    for p in top:
        g.add_node(p, category=cat.get(p, "Unknown"), revenue=float(rev[p]))
    for (a, b), w in pairs.items():
        if w >= min_orders:
            g.add_edge(a, b, weight=w)
    g.remove_nodes_from([n for n in list(g.nodes) if g.degree(n) == 0])
    return g


def plot_graph(g: nx.Graph, title: str, color_attr: str = "category", size_attr: str | None = "revenue") -> go.Figure:
    if not g.nodes:
        return _style(go.Figure(), title + " (no edges)")
    pos = nx.spring_layout(g, seed=7, k=1.2 / max(1, len(g) ** 0.5), weight="weight")
    ex, ey = [], []
    for a, b in g.edges:
        ex += [pos[a][0], pos[b][0], None]
        ey += [pos[a][1], pos[b][1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.8, color="#BBB"), hoverinfo="none",
                               showlegend=False))
    groups = sorted({g.nodes[n].get(color_attr, "") for n in g.nodes})
    sizes = [g.nodes[n].get(size_attr, 1) if size_attr else 1 for n in g.nodes]
    smax = max(sizes) or 1
    for i, grp in enumerate(groups):
        ns = [n for n in g.nodes if g.nodes[n].get(color_attr, "") == grp]
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in ns], y=[pos[n][1] for n in ns], mode="markers+text", name=grp,
            text=ns, textposition="top center", textfont=dict(size=10),
            marker=dict(size=[12 + 28 * ((g.nodes[n].get(size_attr, 1) if size_attr else 1) / smax) for n in ns],
                        color=PALETTE[i % len(PALETTE)], line=dict(width=1, color="white")),
            hovertext=[f"{n}<br>{color_attr}: {grp}<br>links: {g.degree(n)}" for n in ns], hoverinfo="text"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=600)
    return _style(fig, title)


def entity_graph(records: dict, doc_ids: list[str]) -> nx.Graph:
    """Knowledge graph of the entities mentioned in a set of documents."""
    g = nx.Graph()

    def node(name, kind):
        if name:
            g.add_node(str(name), kind=kind)
        return str(name) if name else None

    for d in doc_ids:
        e = records.get(d)
        if not e or not e.get("record"):
            continue
        r, t = e["record"], e["doc_type"]
        doc = node(d, "document")
        order = node(f"order {r['order_id']}" if r.get("order_id") else None, "order")
        if order:
            g.add_edge(doc, order)
        cust = node(r.get("customer_name") or r.get("contact_name") or r.get("customer_id"), "customer")
        for other, kind in ((cust, None), (node(r.get("country") or r.get("ship_country"), "country"), None),
                            (node(r.get("employee"), "employee"), None), (node(r.get("shipper"), "shipper"), None)):
            if other:
                g.add_edge(order or doc, other)
        for it in r.get("items", []):
            p = node(it["product"], "product")
            g.add_edge(order or doc, p)
        if t == "stock_report":
            c = node(r.get("category") or "all categories", "category")
            g.add_edge(doc, c)
            for row in r.get("rows", [])[:15]:
                g.add_edge(c, node(row["product"], "product"))
    return g


# --------------------------------------------------------------------------- chart from a question
class ChartSpec(BaseModel):
    metric: Literal["revenue", "quantity", "orders", "units_sold", "units_in_stock", "days_to_ship"]
    group_by: Literal["category", "country", "product", "customer", "employee", "shipper", "month", "region"]
    chart: Literal["pie", "bar", "line"]
    month_from: Optional[str] = Field(None, description="YYYY-MM inclusive")
    month_to: Optional[str] = Field(None, description="YYYY-MM inclusive")
    country: Optional[str] = None
    category: Optional[str] = None
    top_n: int = 10
    title: str


CHART_SYSTEM = """Turn a request for a chart about Northwind sales data into a chart spec.
Data available: invoice line items (revenue, quantity by category, country, product, customer, month),
shipping orders (orders, days_to_ship by employee, shipper, region, country, month) and
stock reports (units_sold, units_in_stock by category, product, month). Months run 2016-07 to 2018-05.
Pick pie for shares of a whole, line for trends over months, bar otherwise."""

_KEYS = {
    "group_by": [("categor", "category"), ("countr", "country"), ("product", "product"), ("customer", "customer"),
                 ("employee", "employee"), ("shipper", "shipper"), ("region", "region"), ("month", "month"),
                 ("trend", "month"), ("over time", "month")],
    "metric": [("units sold", "units_sold"), ("in stock", "units_in_stock"), ("stock", "units_in_stock"),
               ("days", "days_to_ship"), ("quantit", "quantity"), ("orders", "orders"), ("revenue", "revenue"),
               ("sales", "revenue")],
    "chart": [("pie", "pie"), ("share", "pie"), ("line", "line"), ("trend", "line"), ("bar", "bar")],
}


def spec_from_question(question: str) -> ChartSpec:
    if llm.available():
        return llm.parse(CHART_SYSTEM, question, ChartSpec, max_tokens=2000)
    q = question.lower()

    def pick(kind, default):
        return next((v for k, v in _KEYS[kind] if k in q), default)

    group_by = pick("group_by", "category")
    months = re.findall(r"20\d\d-\d\d", q)
    year = re.search(r"\b(2016|2017|2018)\b", q)
    m_from = months[0] if months else (f"{year.group(1)}-01" if year else None)
    m_to = months[-1] if months else (f"{year.group(1)}-12" if year else None)
    top = re.search(r"top (\d+)", q)
    return ChartSpec(metric=pick("metric", "revenue"), group_by=group_by,
                     chart=pick("chart", "line" if group_by == "month" else "bar"),
                     month_from=m_from, month_to=m_to, top_n=int(top.group(1)) if top else 10,
                     title=question.strip().rstrip("?"))


def chart_from_spec(spec: ChartSpec, t: dict[str, pd.DataFrame]) -> tuple[go.Figure, pd.DataFrame]:
    if spec.metric in ("units_sold", "units_in_stock"):
        df = t["stock"].copy()
    elif spec.metric in ("orders", "days_to_ship") or spec.group_by in ("employee", "shipper", "region"):
        df = t["shipping"].rename(columns={"ship_country": "country"}).copy()
    else:
        df = t["lines"].rename(columns={"customer_id": "customer"}).copy()
    if spec.month_from:
        df = df[df["month"] >= spec.month_from]
    if spec.month_to:
        df = df[df["month"] <= spec.month_to]
    if spec.country and "country" in df:
        df = df[df["country"].str.lower() == spec.country.lower()]
    if spec.category and "category" in df:
        df = df[df["category"].str.lower() == spec.category.lower()]
    if spec.group_by not in df.columns:
        raise ValueError(f"'{spec.group_by}' is not available for metric '{spec.metric}'")
    if spec.metric == "orders":
        agg = df.groupby(spec.group_by).size().reset_index(name="orders")
    elif spec.metric == "days_to_ship":
        agg = df.groupby(spec.group_by, as_index=False)["days_to_ship"].mean().round(1)
    elif spec.metric == "revenue" and "revenue" not in df:
        agg = df.groupby(spec.group_by, as_index=False)["total"].sum().rename(columns={"total": "revenue"})
    else:
        agg = df.groupby(spec.group_by, as_index=False)[spec.metric].sum()
    if spec.group_by == "month":
        agg = agg.sort_values("month")
    else:
        agg = agg.nlargest(spec.top_n, spec.metric)
    x, y = spec.group_by, spec.metric
    if spec.chart == "pie":
        fig = px.pie(agg, names=x, values=y, hole=0.45, color_discrete_sequence=PALETTE)
    elif spec.chart == "line":
        fig = px.line(agg, x=x, y=y, markers=True, color_discrete_sequence=PALETTE)
    else:
        fig = px.bar(agg, x=x, y=y, text_auto=".3s", color_discrete_sequence=PALETTE)
    return _style(fig, spec.title), agg
