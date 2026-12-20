"""Export the dashboard charts as PNG files (for reports and slides).

Needs: pip install "kaleido==0.2.1"   (bundles its own headless browser)
Usage: python scripts/export_charts.py [--out docs/img]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import plotly  # noqa: E402
from kaleido.scopes.plotly import PlotlyScope  # noqa: E402

from docrag import config, extraction, viz  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "img"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = json.loads(config.RECORDS_PATH.read_text())
    t = extraction.tables(recs)
    spec = viz.spec_from_question("Average days to ship by shipper")
    figs = {
        "pie_revenue_by_category": viz.pie_revenue_by_category(t["lines"]),
        "bar_revenue_by_country": viz.bar_revenue_by_country(t["lines"]),
        "area_monthly_revenue": viz.line_monthly_revenue(t["lines"]),
        "sankey_fulfilment": viz.sankey_fulfilment(t["shipping"]),
        "graph_products_bought_together": viz.plot_graph(
            viz.cooccurrence_graph(t["lines"], top_products=30, min_orders=3),
            "Products bought together (edge = at least 3 shared orders, size = revenue)"),
        "graph_entities_order_10248": viz.plot_graph(
            viz.entity_graph(recs, ["order_10248", "invoice_10248", "purchase_orders_10248"]),
            "Entity graph for order 10248 (from three documents)", color_attr="kind", size_attr=None),
        "chart_from_question_days_to_ship": viz.chart_from_spec(spec, t)[0],
    }
    js = os.path.join(os.path.dirname(plotly.__file__), "package_data", "plotly.min.js")
    scope = PlotlyScope(plotlyjs=js)
    for name, fig in figs.items():
        (out / f"{name}.png").write_bytes(scope.transform(fig.to_plotly_json(), format="png", width=1100, height=620))
        print("wrote", out / f"{name}.png")


if __name__ == "__main__":
    main()
