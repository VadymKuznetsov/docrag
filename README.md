# DocRAG: document analysis, extraction and visualization with RAG

A Streamlit app that indexes a corpus of business PDFs, answers questions about them with
citations, extracts structured data, and draws charts and graphs on top of it. It also covers
all four optional ("Ninja") challenges and has an evaluation harness with a 34-question set.

| | |
|---|---|
| **Framework** | LangChain (documents, splitter, `langchain-chroma` vector store) + Chroma + Anthropic SDK (Claude) |
| **Embeddings** | all-MiniLM-L6-v2 (ONNX, local CPU, no key needed) |
| **LLM** | Claude Opus 5.5 (`claude-opus-5-5`) for answers, extraction, vision, chart specs and the evaluation judge |
| **Dataset** | Kaggle [Company Documents Dataset](https://www.kaggle.com/datasets/ayoubcherguelaine/company-documents-dataset): 2,676 Northwind invoices, purchase orders, shipping orders and stock reports (PDF) |
| **UI** | Streamlit + Plotly + NetworkX |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py          # 2,676 PDFs into data/raw (Hugging Face mirror of the Kaggle dataset)
python scripts/make_dashboards.py        # 6 image-only chart PDFs for the multi-modal demo
ant auth login                           # or: export ANTHROPIC_API_KEY=...   (optional, see "Offline mode")
python cli.py sync                       # build the index (~1 minute on a laptop CPU)
streamlit run app.py
```

Optional: `apt install tesseract-ocr` (or `brew install tesseract`) for the offline OCR fallback.

## What the app does

| Tab | What you get |
|---|---|
| 💬 Ask | Answer with `[doc_id]` citations, the retrieved chunks, and an entity graph (order, customer, products, employee, shipper) of the sources |
| 📊 Dashboard | KPIs, **pie** (revenue by category), bar (revenue by country), area (monthly revenue by category), **Sankey** (employee → shipper → region), **network graph** (products bought together), stock chart |
| 📈 Chart from a question | "Revenue share by category in 2017 as a pie" → Claude writes a validated `ChartSpec` (Pydantic structured output) → chart + data table |
| 📁 Corpus | Upload PDFs, incremental sync, Claude extraction for documents the parser can't read |
| 🧪 Evaluation | Runs `eval/run_eval.py` and shows the metrics |

The role picker in the sidebar (admin, finance, sales, warehouse) changes what retrieval, answers and dashboards can see.

![pie](docs/img/pie_revenue_by_category.png)
![graph](docs/img/graph_products_bought_together.png)
![sankey](docs/img/sankey_fulfilment.png)

## Architecture

```
PDF ─► PyMuPDF ─► layout-aware parser ──► structured record ──► pandas tables ─► charts / graphs
          │            (rules; Claude structured output for unknown layouts)
          │                  └─► linearized text ─┐
          └─► embedded images ─► Claude vision ───┴─► chunks + metadata (doc_type, order_id, month, acl_<role>)
                                (OCR offline)              │
                                                           ▼
                        Chroma (MiniLM) + BM25 ─► hybrid RRF + self-query boosts ─► Claude answer with citations
```

Key design decisions:

* **Layout-aware parsing.** PyMuPDF returns PDF tables one cell per line ("Quantity / Unit Price / 11 / Queso Cabrales / 12 ..."), which embeds poorly. The parser rebuilds rows ("Product: Queso Cabrales, quantity 12, unit price 14.0") and that text is what gets embedded. 2,651 of 2,659 documents parse; the rest (a two-page variant and image-only PDFs) use Claude extraction or vision.
* **Hybrid retrieval with self-query.** Embeddings can't tell "order 10248" from "order 10295". The `hybrid_sq` retriever fuses vector and BM25 rankings (reciprocal rank fusion) and adds boosts for ids, months and document-type words found in the question. On the eval set this takes hit@5 from 0.15 (vector only) to 1.00.
* **Grounded generation.** Documents are passed inside `<document id=...>` tags and treated as data. The model must cite every fact and reply with a fixed sentence when the answer isn't there. Requests use adaptive thinking at `low` effort and server-side refusal fallback (`fallbacks="default"`).

## Ninja challenges

1. **Corpus updates without a vector DB rebuild** (`docrag/index.py`, `sync()`): a manifest stores each file's SHA-256 and chunk ids. New files are embedded, changed files have their old chunks deleted and new ones added, deleted files are removed, and unchanged files are skipped. `eval/test_incremental.py` adds 5, edits 1 and deletes 2 PDFs: **6 chunks embedded instead of 43 (86% less work)**, and all 5 checks pass (new total visible, old total gone, deleted docs gone, new docs present, no duplicates).
2. **Access-control aware RAG** (`docrag/acl.py`): every chunk has `acl_<role>` metadata, and the filter is applied *inside* both retrievers before ranking, so forbidden text never reaches the prompt. Dashboards respect the same policy. Every eval question run under every role and retriever: **2,720 chunks returned, 0 forbidden**.
3. **Multi-modal RAG** (`docrag/multimodal.py`): images inside PDFs are sent to Claude vision, which transcribes chart values or returns DECORATIVE for logos. Results are cached by image hash (the logo in 830 purchase orders costs one call). The dashboard PDFs have no text layer at all, so their numbers exist only as pixels. Offline, Tesseract OCR reads the values (value recall 0.92) but loses which bar they belong to (category-value accuracy 0.00), which is exactly the gap vision fills.
4. **RAG evaluation**: precision, recall, hit rate, MRR, answer correctness, groundedness (Claude as judge, plus an offline number-grounding check), citation accuracy, refusal accuracy, ACL leakage and extraction accuracy. See below.

## Evaluation

* `eval/eval_set.jsonl`: 34 questions in 10 categories (invoice totals, shippers, employees, contacts, quantities, stock, chart values, unanswerable questions, access-denied and access-allowed). Gold answers and gold documents come from the parsed records with a fixed seed and were spot-checked against the PDFs (`eval/build_eval_set.py`).
* `python eval/run_eval.py` writes `eval/results/report_offline.md`, `metrics.json` and per-question CSVs. With credentials it adds a Claude column and the LLM-judge groundedness score next to the offline baseline.
* `python eval/test_incremental.py` writes `eval/results/incremental.md`.

Results with no credentials (`eval/results/report_offline.md`):

| Retriever (k=5) | hit | precision | recall | MRR |
|---|---|---|---|---|
| dense (vector only) | 0.15 | 0.03 | 0.10 | 0.08 |
| BM25 | 0.70 | 0.18 | 0.69 | 0.67 |
| hybrid (RRF) | 0.59 | 0.13 | 0.52 | 0.31 |
| **hybrid + self-query** | **1.00** | 0.21 | 0.86 | **1.00** |

Precision@5 can't go above 0.2 to 0.6 here because each question has only 1 to 3 relevant documents.

| Answers (extractive baseline, no LLM) | value |
|---|---|
| answer correctness, answerable questions | 0.85 |
| refusal accuracy, all questions | 0.94 |
| declines when it should | 0.71 |
| citation accuracy | 1.00 |
| number groundedness | 1.00 |
| ACL leakage | 0 / 2,720 chunks |
| line items sum to printed total | 1.00 |
| invoice total equals shipping order total | 1.00 |

Caveats, stated plainly:
* The eval set is small and was written alongside the retriever. The self-query step targets explicit ids and months, which every lookup question here contains. Questions phrased without ids would score lower.
* The offline baseline's small synonym list was tuned on this set, so treat it as a reference point, not a fair competitor.
* The Claude column and the judge's groundedness scores appear once you run the eval with credentials (about 70 API calls).

## Offline mode

Without Anthropic credentials everything still runs: answers are extractive (best-matching lines plus a citation), extraction uses the rule parser, images use OCR, and the judge is skipped. Set `DOCRAG_LLM=offline` to force this mode, or `claude` to require Claude.

## Configuration (environment variables)

| Variable | Default | |
|---|---|---|
| `DOCRAG_MODEL` | `claude-opus-5-5` | model for answers, extraction, vision, charts |
| `DOCRAG_JUDGE_MODEL` | same | model for the groundedness judge |
| `DOCRAG_EFFORT` | `low` | `low`, `medium` or `high` |
| `DOCRAG_LLM` | `auto` | `auto`, `claude` or `offline` |
| `DOCRAG_DATA_DIR` | `data/raw` | PDF folder (sub-folders per document type, plus `uploads/`) |
| `DOCRAG_TOP_K` | `5` | chunks per answer |

## Project layout

```
app.py                    Streamlit UI
cli.py                    sync | ask | chart | extract
docrag/parsers.py         PDF loading, type detection, layout-aware parsing
docrag/index.py           Chroma + BM25, incremental sync, hybrid/self-query retrieval
docrag/acl.py             role policy and retrieval filters
docrag/multimodal.py      image -> text (Claude vision, OCR fallback), cached by hash
docrag/rag.py             grounded answers with citations, offline baseline
docrag/extraction.py      Claude structured extraction, analytics tables
docrag/viz.py             charts, graphs, chart-from-question
docrag/llm.py             Anthropic SDK wrapper (structured outputs, vision, refusal fallback)
eval/                     eval set, builder, runner, incremental test, results
scripts/                  dataset download, dashboard generator, chart export
```
