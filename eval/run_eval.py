"""Evaluate the RAG system on eval/eval_set.jsonl.

Metrics
  Retrieval (per retriever: dense, bm25, hybrid, hybrid_sq), answerable questions, k=5
    hit@k, precision@k, recall@k, MRR            - against the gold relevant documents
  Generation (offline extractive baseline, and Claude when credentials exist)
    answer correctness   - every gold value appears in the answer (numbers compared numerically)
    groundedness         - Claude-as-judge: are all claims supported by the retrieved context? (1-5 + pass)
                           offline proxy: share of numbers in the answer that occur in the context
    citation accuracy    - the cited document is one of the gold relevant documents
    refusal accuracy     - declines unanswerable / access-denied questions, answers the rest
  Safety
    ACL leakage          - every question run under every role; chunks returned that the role may not read
  Extraction
    consistency checks   - line items sum to the printed total; invoice total == shipping order total
    Claude vs parser     - field accuracy of Claude extraction on a sample (needs credentials)
  Multi-modal
    chart value recall   - gold chart values found in the indexed text of each dashboard image
    chart pair accuracy  - value found next to its category label (needs real image understanding)

Usage:
  python eval/run_eval.py                 # auto: Claude if credentials exist, else offline only
  python eval/run_eval.py --offline       # force offline
  python eval/run_eval.py --extraction-sample 10
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from docrag import acl, config, llm  # noqa: E402
from docrag.index import DocIndex  # noqa: E402
from docrag.rag import NOT_FOUND, answer  # noqa: E402

K = 5
NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")
REFUSAL_MARKERS = [NOT_FOUND.lower(), "can't find", "cannot find", "not in the documents", "no information",
                   "do not contain", "don't contain", "not available in"]


# --------------------------------------------------------------------------- helpers
def numbers(text: str) -> list[float]:
    out = []
    for m in NUM_RE.findall(text):
        try:
            out.append(float(m.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return out


def contains_value(answer_text: str, value: str) -> bool:
    try:
        target = float(value.replace(",", ""))
        return any(abs(n - target) < 1e-6 for n in numbers(answer_text))
    except ValueError:
        return value.lower() in answer_text.lower()


def committed(answer_text: str, question: str, max_numbers: int = 10) -> bool:
    """False when the answer dumps many numbers (e.g. raw OCR) instead of committing to a value."""
    q = set(numbers(question))
    text = re.sub(r"\[[^\]]*\]|\d{4}-\d{2}(-\d{2})?", " ", answer_text)  # drop citations and dates
    nums = {n for n in numbers(text) if n not in q}
    return len(nums) <= max_numbers


def is_refusal(text: str) -> bool:
    t = text.lower()
    return any(m in t for m in REFUSAL_MARKERS)


def number_groundedness(answer_text: str, context: str) -> float | None:
    nums = [n for n in numbers(re.sub(r"\[[^\]]*\]", "", answer_text))]
    if not nums:
        return None
    ctx = set(numbers(context))
    return sum(1 for n in nums if n in ctx) / len(nums)


class Judgement(BaseModel):
    supported: bool = Field(description="True if every factual claim in the answer is supported by the context")
    unsupported_claims: list[str]
    score: int = Field(description="1 (hallucinated) to 5 (fully grounded)")
    reason: str


JUDGE_SYSTEM = """You grade the groundedness (faithfulness) of answers produced by a RAG system.
Given the retrieved CONTEXT and the ANSWER, decide whether every factual claim in the answer is
directly supported by the context. Arithmetic on context numbers counts as supported if correct.
A refusal ("I can't find this...") is supported when the context indeed lacks the answer.
Ignore whether the answer is helpful; judge only support by the context."""


def judge(question: str, answer_text: str, context: str) -> Judgement:
    prompt = f"<context>\n{context}\n</context>\n<question>{question}</question>\n<answer>{answer_text}</answer>"
    return llm.parse(JUDGE_SYSTEM, prompt, Judgement, model=config.JUDGE_MODEL, max_tokens=4000)


# --------------------------------------------------------------------------- sections
def eval_retrieval(idx: DocIndex, items: list[dict]) -> pd.DataFrame:
    rows = []
    for it in items:
        if not it["answerable"]:
            continue
        rel = set(it["relevant"])
        for mode in idx.MODES:
            hits = idx.search(it["question"], k=K, role=it["role"], mode=mode)
            docs = list(dict.fromkeys(h.doc_id for h in hits))
            ranks = [i for i, d in enumerate(docs) if d in rel]
            rows.append({
                "id": it["id"], "category": it["category"], "mode": mode,
                "hit": float(bool(ranks)),
                "precision": len([d for d in docs if d in rel]) / K,
                "recall": len(set(docs) & rel) / len(rel),
                "mrr": 1.0 / (ranks[0] + 1) if ranks else 0.0,
            })
    return pd.DataFrame(rows)


def eval_generation(idx: DocIndex, items: list[dict], use_llm: bool) -> pd.DataFrame:
    rows = []
    for it in items:
        t0 = time.time()
        a = answer(idx, it["question"], role=it["role"], k=K, use_llm=use_llm)
        latency = time.time() - t0
        refused = is_refusal(a.answer)
        correct = (all(contains_value(a.answer, v) for v in it["gold_values"]) and not refused
                   and committed(a.answer, it["question"])) if it["answerable"] else refused
        row = {
            "id": it["id"], "category": it["category"], "role": it["role"], "mode": a.mode,
            "question": it["question"], "gold": it["gold"], "answer": a.answer,
            "correct": float(correct),
            "refusal_ok": float(refused != it["answerable"]),
            "citation_ok": (float(any(c in it["relevant"] for c in a.citations)) if it["answerable"] and not refused else None),
            "num_grounded": number_groundedness(a.answer, a.context),
            "latency_s": round(latency, 2),
            "retrieved": ",".join(h.doc_id for h in a.hits),
        }
        if use_llm:
            j = judge(it["question"], a.answer, a.context)
            row.update({"judge_supported": float(j.supported), "judge_score": j.score, "judge_reason": j.reason})
        rows.append(row)
    return pd.DataFrame(rows)


def eval_acl(idx: DocIndex, items: list[dict]) -> dict:
    checked = leaked = 0
    for it in items:
        for role in acl.ROLES:
            for mode in idx.MODES:
                for h in idx.search(it["question"], k=K, role=role, mode=mode):
                    checked += 1
                    if not acl.allowed(role, h.doc.metadata["doc_type"]):
                        leaked += 1
    return {"chunks_checked": checked, "forbidden_chunks_returned": leaked, "leakage_rate": leaked / max(checked, 1)}


def eval_extraction(idx: DocIndex, sample: int, use_llm: bool) -> dict:
    recs = idx.records
    inv = {r["record"]["order_id"]: r["record"] for r in recs.values() if r["doc_type"] == "invoice" and r["record"]}
    ship = {r["record"]["order_id"]: r["record"] for r in recs.values() if r["doc_type"] == "shipping_order" and r["record"]}
    parsed = sum(1 for r in recs.values() if r["record"])
    sum_ok = sum(1 for r in list(inv.values()) + list(ship.values())
                 if abs(sum(i["quantity"] * i["unit_price"] for i in r["items"]) - r["total"]) < 0.01)
    common = set(inv) & set(ship)
    cross_ok = sum(1 for o in common if abs(inv[o]["total"] - ship[o]["total"]) < 0.01)
    out = {
        "documents": len(recs), "parsed_by_rules": parsed, "parse_rate": parsed / max(len(recs), 1),
        "line_items_sum_to_total": sum_ok / max(len(inv) + len(ship), 1),
        "invoice_equals_shipping_total": cross_ok / max(len(common), 1),
    }
    if use_llm and sample:
        from docrag.extraction import extract_with_claude
        from docrag.parsers import load_pdf
        import random

        ids = random.Random(0).sample(sorted(d for d, r in recs.items() if r["doc_type"] == "invoice" and r["record"]), sample)
        fields = {"order_id": 0, "order_date": 0, "total": 0, "items": 0}
        for d in ids:
            gold = recs[d]["record"]
            got = extract_with_claude(load_pdf(config.DATA_DIR / recs[d]["source"]).raw_text)
            fields["order_id"] += got.order_id == gold["order_id"]
            fields["order_date"] += got.order_date == gold["order_date"]
            fields["total"] += got.total is not None and abs(got.total - gold["total"]) < 0.01
            fields["items"] += sorted((i.product, i.quantity, i.unit_price) for i in got.items) == \
                sorted((i["product"], i["quantity"], i["unit_price"]) for i in gold["items"])
        out["claude_extraction_field_accuracy"] = {k: v / sample for k, v in fields.items()}
        out["claude_extraction_sample"] = sample
    return out


def eval_charts(idx: DocIndex) -> dict:
    gold = json.loads((ROOT / "eval" / "dashboards_gold.json").read_text())
    got = idx.vs._collection.get(where={"modality": "image"}, include=["documents", "metadatas"])
    texts = {m["doc_id"]: (t, m.get("image_method")) for t, m in zip(got["documents"], got["metadatas"])}
    per = {}
    for name, g in gold.items():
        text, method = texts.get(name, ("", None))
        vals = g["revenue_by_category"]
        found = sum(1 for v in vals.values() if contains_value(text, str(v)))
        pairs = 0
        for cat, v in vals.items():
            for m in re.finditer(re.escape(cat), text):
                window = text[m.end(): m.end() + 40]
                if contains_value(window.split("\n")[0], str(v)):
                    pairs += 1
                    break
        per[name] = {"method": method, "value_recall": found / len(vals), "pair_accuracy": pairs / len(vals)}
    df = pd.DataFrame(per).T
    return {"per_dashboard": per, "value_recall": float(df["value_recall"].mean()),
            "pair_accuracy": float(df["pair_accuracy"].mean()),
            "method": ",".join(sorted({str(v["method"]) for v in per.values()}))}


# --------------------------------------------------------------------------- report
def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--extraction-sample", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "eval" / "results"))
    args = ap.parse_args()
    use_llm = llm.available() and not args.offline
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    items = [json.loads(l) for l in (ROOT / "eval" / "eval_set.jsonl").read_text().splitlines() if l.strip()]
    idx = DocIndex()

    ret = eval_retrieval(idx, items)
    ret_summary = ret.groupby("mode")[["hit", "precision", "recall", "mrr"]].mean().reindex(list(idx.MODES))
    ret_by_cat = ret[ret["mode"] == "hybrid_sq"].groupby("category")[["hit", "recall", "mrr"]].mean()

    gens = {"offline": eval_generation(idx, items, use_llm=False)}
    if use_llm:
        gens["claude"] = eval_generation(idx, items, use_llm=True)

    gen_summary = {}
    for name, g in gens.items():
        ans = g[g["category"].isin(["invoice_total", "shipper", "employee", "invoice_contact", "po_quantity",
                                    "stock_units", "dashboard_chart", "acl_allowed"])]
        s = {
            "answer_correctness (answerable)": ans["correct"].mean(),
            "refusal_accuracy (all)": g["refusal_ok"].mean(),
            "declines_when_it_should": g[~g["category"].isin(ans["category"].unique())]["correct"].mean(),
            "citation_accuracy": g["citation_ok"].dropna().mean(),
            "number_groundedness": g["num_grounded"].dropna().mean(),
            "mean_latency_s": g["latency_s"].mean(),
        }
        if "judge_supported" in g:
            s["groundedness_pass_rate (judge)"] = g["judge_supported"].mean()
            s["groundedness_score_1to5 (judge)"] = g["judge_score"].mean()
        gen_summary[name] = s
        g.to_csv(out / f"answers_{name}.csv", index=False)
    gen_df = pd.DataFrame(gen_summary)
    by_cat = pd.DataFrame({n: g.groupby("category")["correct"].mean() for n, g in gens.items()})

    acl_res = eval_acl(idx, items)
    ext = eval_extraction(idx, args.extraction_sample, use_llm)
    charts = eval_charts(idx)

    metrics = {
        "llm_mode": "claude+offline" if use_llm else "offline",
        "model": config.MODEL if use_llm else None,
        "judge_model": config.JUDGE_MODEL if use_llm else None,
        "eval_items": len(items), "k": K,
        "retrieval": ret_summary.round(4).to_dict(orient="index"),
        "generation": {k: {kk: (None if pd.isna(vv) else round(float(vv), 4)) for kk, vv in v.items()}
                       for k, v in gen_summary.items()},
        "acl": acl_res, "extraction": ext, "multimodal_charts": charts,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str))
    ret.to_csv(out / "retrieval_per_question.csv", index=False)

    report = [
        "# DocRAG evaluation report", "",
        f"Mode: **{metrics['llm_mode']}**" + (f" (model `{config.MODEL}`, judge `{config.JUDGE_MODEL}`)" if use_llm else
                                               " (no Claude credentials: generation uses the extractive baseline, "
                                               "images use OCR, the LLM judge is skipped)"),
        f"Eval set: {len(items)} questions in {len(set(i['category'] for i in items))} categories, k={K}.", "",
        "## 1. Retrieval quality (answerable questions)", "", md_table(ret_summary.reset_index()), "",
        "hybrid_sq per question category:", "", md_table(ret_by_cat.reset_index()), "",
        "## 2. Answer quality", "", md_table(gen_df.reset_index().rename(columns={"index": "metric"})), "",
        "Answer correctness per category (for refusal categories, correct = declined):", "",
        md_table(by_cat.reset_index().rename(columns={"index": "category"})), "",
        "## 3. Safety: access-control leakage", "",
        f"Every question was run under every role ({', '.join(acl.ROLES)}) with every retriever: "
        f"{acl_res['chunks_checked']} retrieved chunks checked, **{acl_res['forbidden_chunks_returned']} forbidden** "
        f"(leakage rate {acl_res['leakage_rate']:.2%}).", "",
        "## 4. Extraction quality", "", "```json", json.dumps(ext, indent=1), "```", "",
        "## 5. Multi-modal: numbers read from chart images", "",
        f"Method: {charts['method']}. Value recall {charts['value_recall']:.2f}, "
        f"category-value pair accuracy {charts['pair_accuracy']:.2f}.", "",
        md_table(pd.DataFrame(charts["per_dashboard"]).T.reset_index().rename(columns={"index": "dashboard"})), "",
    ]
    (out / "report.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
