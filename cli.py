"""Command line interface.

  python cli.py sync                       # index data/raw incrementally
  python cli.py ask "Which shipper delivered order 10250?" --role sales
  python cli.py chart "revenue share by category in 2017" --out chart.html
  python cli.py extract                    # Claude extraction for documents the parser could not read
"""
from __future__ import annotations

import argparse

from docrag import acl, extraction, viz
from docrag.index import DocIndex
from docrag.rag import answer


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync")
    s.add_argument("--no-images", action="store_true")
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--role", default="admin", choices=list(acl.ROLES))
    a.add_argument("--mode", default="hybrid_sq", choices=list(DocIndex.MODES))
    a.add_argument("-k", type=int, default=5)
    c = sub.add_parser("chart")
    c.add_argument("request")
    c.add_argument("--role", default="admin", choices=list(acl.ROLES))
    c.add_argument("--out", default="chart.html")
    sub.add_parser("extract")
    args = ap.parse_args()

    idx = DocIndex()
    if args.cmd == "sync":
        print(idx.sync(describe_images=not args.no_images,
                       progress=lambda n, t, r: print(f"{n}/{t} {r}") if n % 250 == 0 or n == t else None))
    elif args.cmd == "ask":
        res = answer(idx, args.question, role=args.role, k=args.k, mode=args.mode)
        print(res.answer)
        print("\nSources:", ", ".join(h.doc_id for h in res.hits))
    elif args.cmd == "chart":
        recs = {d: r for d, r in idx.records.items() if acl.allowed(args.role, r["doc_type"])}
        spec = viz.spec_from_question(args.request)
        fig, data = viz.chart_from_spec(spec, extraction.tables(recs))
        fig.write_html(args.out)
        print(spec.model_dump_json(indent=1))
        print(data.to_string(index=False))
        print(f"\nSaved {args.out}")
    elif args.cmd == "extract":
        print(f"Extracted {extraction.fill_missing_with_claude(idx)} document(s) with Claude.")


if __name__ == "__main__":
    main()
