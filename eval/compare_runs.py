"""Compare several evaluation runs side by side.

Each run of run_eval.py writes metrics.json into its --out folder. Example:
  python eval/run_eval.py --out eval/results/run_claude-opus-5-5
  DOCRAG_MODEL=claude-sonnet-5-5 DOCRAG_JUDGE_MODEL=claude-opus-5-5 \
      python eval/run_eval.py --out eval/results/run_claude-sonnet-5-5
  python eval/compare_runs.py            # eval/results/metrics.json + eval/results/run_*/metrics.json
  python eval/compare_runs.py a/metrics.json b/metrics.json   # or name the runs explicitly

Prints a markdown table: the offline baseline once, then one column per LLM run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"

ROWS = [
    ("answer_correctness (answerable)", "generation"),
    ("refusal_accuracy (all)", "generation"),
    ("declines_when_it_should", "generation"),
    ("citation_accuracy", "generation"),
    ("number_groundedness", "generation"),
    ("groundedness_pass_rate (judge)", "generation"),
    ("groundedness_score_1to5 (judge)", "generation"),
    ("mean_latency_s", "generation"),
]


def default_paths() -> list[str]:
    """Runs 1 + 2 at the top of eval/results, then every run_*/ folder (run 3 and later)."""
    found = [RESULTS / "metrics.json", *sorted(RESULTS.glob("run_*/metrics.json"))]
    return [str(p) for p in found if p.exists()]


def main(paths: list[str]) -> None:
    paths = paths or default_paths()
    if not paths:
        sys.exit(f"No metrics.json found in {RESULTS}. Run eval/run_eval.py first.")
    runs = [json.loads(Path(p).read_text()) for p in paths]
    cols: list[tuple[str, dict]] = []
    offline = next((r for r in runs if "offline" in r["generation"]), None)
    if offline:
        cols.append(("offline baseline", {**offline["generation"]["offline"], **_extra(offline, "offline")}))
    for r in runs:
        if "claude" in r["generation"]:
            name = f"{r['model']}" + (f" (judge {r['judge_model']})" if r.get("judge_model") else "")
            cols.append((name, {**r["generation"]["claude"], **_extra(r, "claude")}))
    keys = [k for k, _ in ROWS] + ["chart value recall", "chart category-value accuracy", "claude extraction accuracy (line items)"]
    print("| metric | " + " | ".join(c for c, _ in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for k in keys:
        cells = []
        for _, d in cols:
            v = d.get(k)
            cells.append("-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v)))
        print(f"| {k} | " + " | ".join(cells) + " |")


def _extra(run: dict, which: str) -> dict:
    mm = run.get("multimodal_charts", {})
    ext = run.get("extraction", {}).get("claude_extraction_field_accuracy", {})
    llm_run = which == "claude"
    return {
        "chart value recall": mm.get("value_recall") if (llm_run == ("claude" in mm.get("method", ""))) else None,
        "chart category-value accuracy": mm.get("pair_accuracy") if (llm_run == ("claude" in mm.get("method", ""))) else None,
        "claude extraction accuracy (line items)": ext.get("items") if llm_run else None,
    }


if __name__ == "__main__":
    main(sys.argv[1:])
