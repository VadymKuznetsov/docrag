# DocRAG: document analysis, extraction and visualization with RAG

DocRAG is a Streamlit app that indexes a corpus of business PDFs. It answers questions about them with
citations, extracts structured data, and draws charts and graphs from that data. It implements the
mandatory task and all four optional ("Ninja") challenges. An evaluation harness compares an offline
baseline with Claude on a 34-question set, and re-grades Claude's answers with an independent judge model.

**Contents:** [1. Task coverage](#1-task-coverage) · [2. Quick start](#2-quick-start) · [3. Dataset](#3-dataset) ·
[4. Architecture](#4-architecture) · [5. Components](#5-components-in-detail) · [6. Evaluation](#6-evaluation) ·
[7. Results: offline vs Claude](#7-results-offline-vs-claude-vs-independent-judge) · [8. Findings](#8-findings) ·
[9. Limitations](#9-limitations-and-honest-caveats) · [10. Adding another run](#10-how-to-add-another-run) ·
[11. Configuration](#11-configuration) · [12. Project layout](#12-project-layout)

---

## 1. Task coverage

| Requirement | Where it is implemented | Evidence |
|---|---|---|
| Choose a GenAI framework | LangChain (`langchain-core`, `langchain-chroma`, `langchain-text-splitters`), Chroma, Anthropic SDK | `docrag/index.py`, `docrag/llm.py` |
| Analyze documents | PDF parsing, hybrid retrieval, grounded Q&A with citations | `docrag/parsers.py`, `docrag/rag.py`; answer correctness 1.00 with Claude |
| Extract data | Rule parser plus Claude structured outputs (Pydantic) | `docrag/extraction.py`; Claude field accuracy 1.00 on a 10-invoice sample |
| Visualize: graph or diagram, pie chart | Pie, bar, area, Sankey diagram, product network graph, entity graph, chart from a question | `docrag/viz.py`, Dashboard tab, `docs/img/` |
| At least one evaluation metric with a small eval set | 34-question set, about 15 metrics covering quality and safety | `eval/`, section 6 |
| Ninja 1: corpus updates without a vector DB rebuild | Hash manifest with deterministic chunk ids and add/update/delete | `eval/test_incremental.py`: 86% less embedding work |
| Ninja 2: access-control aware RAG | Role metadata on each chunk, filtered before ranking | 0 forbidden chunks out of 2,720 |
| Ninja 3: multi-modal RAG | Claude vision reads chart images inside PDFs (OCR fallback offline) | category-value accuracy 1.00 with Claude vs 0.00 with OCR |
| Ninja 4: evaluate the RAG | Precision, recall, hit rate, MRR, correctness, groundedness (LLM judge), citations, refusals | section 7 |

## 2. Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py          # 2,676 PDFs into data/raw (Hugging Face mirror of the Kaggle dataset)
python scripts/make_dashboards.py        # 6 image-only chart PDFs for the multi-modal demo
ant auth login                           # or: export ANTHROPIC_API_KEY=...  (optional, see Offline mode)
python cli.py sync                       # build the index (~1 minute on a laptop CPU)
streamlit run app.py
```

Optional: `apt install tesseract-ocr` (or `brew install tesseract`) for the offline OCR fallback.

Command line:

```bash
python cli.py ask "Which shipping company delivered order 10250?" --role sales
python cli.py chart "Revenue share by category in 2017 as a pie" --out chart.html
python cli.py extract                    # Claude extraction for PDFs the parser can't read
python eval/run_eval.py                  # evaluation (offline baseline + Claude if credentials exist)
python eval/test_incremental.py          # Ninja 1 demo
python eval/compare_runs.py
```

### App tabs

| Tab | What you get |
|---|---|
| 💬 Ask | An answer with `[doc_id]` citations, the retrieved chunks with scores, and an entity graph of the sources (order, customer, products, employee, shipper). You can switch retrievers and k. |
| 📊 Dashboard | KPIs, **pie** (revenue by category), bar (revenue by country), area (monthly revenue by category), **Sankey** (employee → shipper → region), **network graph** (products bought together), stock chart |
| 📈 Chart from a question | "Revenue share by category in 2017 as a pie" → Claude writes a validated `ChartSpec` → chart, spec and data table |
| 📁 Corpus | Upload PDFs, incremental sync, Claude extraction for documents the parser can't read |
| 🧪 Evaluation | Runs `eval/run_eval.py` and shows the metrics |

The **role** picker in the sidebar (admin, finance, sales, warehouse) controls what retrieval, answers and dashboards can see.

## 3. Dataset

Kaggle [Company Documents Dataset](https://www.kaggle.com/datasets/ayoubcherguelaine/company-documents-dataset): business documents from the Northwind sample company, generated as PDFs. `scripts/download_data.py` pulls the identical copy from Hugging Face (`AyoubChLin/CompanyDocuments`) because that needs no login.

| Folder | Documents | Content |
|---|---|---|
| invoices | 830 | customer, address, phone, line items, total |
| purchase_orders | 830 | order, date, contact, line items (one logo image each) |
| shipping_orders | 809 | ship-to address, region, employee, shipper, dates, line items, total |
| stock_reports | 184 | month × category: units sold, units in stock, unit price |
| stock_reports_monthly | 23 | the same data merged per month: **not indexed** (duplicates) |
| dashboards (generated) | 6 | bar charts of monthly revenue per category, **image only** |

The dataset has no charts, so `scripts/make_dashboards.py` computes monthly revenue per category from the invoices and renders each month as a picture inside a PDF with no text layer. Their true values are in `eval/dashboards_gold.json`. In total, 2,659 documents are indexed.

![dashboard](docs/img/dashboard_image_2017-03.png)

## 4. Architecture

```
                    ┌──────────────── ingestion (cli.py sync / Corpus tab) ───────────────┐
 PDF ─► PyMuPDF ─┬─► type detection ─► layout-aware parser ─► record ─► records.json ─► pandas tables ─► charts, graphs
                 │                         │  (Claude structured output for unknown layouts)
                 │                         └─► linearized text ──┐
                 └─► embedded images ─► Claude vision (OCR) ─────┴─► chunks + metadata
                                        cached by image hash          doc_type, order_id, month, acl_<role>
                                                                         │
                         manifest.json (sha256 → chunk ids) ◄────────────┤ incremental add / update / delete
                                                                         ▼
 question ─► self-query (ids, months, doc types) ─► Chroma (MiniLM) + BM25, both pre-filtered by role
                                                  ─► reciprocal rank fusion + boosts ─► top-k
                                                  ─► Claude: grounded answer with [doc_id] citations
```

| Layer | Choice | Why |
|---|---|---|
| PDF text and images | PyMuPDF | Fast, gives text and embedded images per page |
| Chunking | LangChain `RecursiveCharacterTextSplitter` (1,200 / 150) | Most documents fit in one chunk; long stock reports split on line items |
| Embeddings | all-MiniLM-L6-v2, ONNX on CPU, as a LangChain `Embeddings` | Free, local, no key needed to index |
| Vector store | Chroma (persistent, cosine) via `langchain-chroma` | Metadata filters (ACL) and deletes by id (incremental updates) |
| Keyword search | BM25 (`rank-bm25`) | Exact ids and product names |
| LLM | Claude Opus 5.5, adaptive thinking, effort `low`, server-side refusal fallback | Answers, extraction, vision, chart specs, judge |
| UI and charts | Streamlit, Plotly, NetworkX | Interactive charts and graphs |

## 5. Components in detail

### 5.1 Layout-aware parsing (`docrag/parsers.py`)
PyMuPDF returns PDF tables one cell per line ("Quantity / Unit Price / 11 / Queso Cabrales / 12 / 14.0"), which embeds and retrieves poorly. A parser for each document type rebuilds the rows into a structured record and a readable text, and that text is what gets embedded:

```
INVOICE invoice_10248 for order 10248, dated 2016-07-04.
Customer ID VINET; contact Paul Henriot; address 59 rue de l'Abbaye, 51100 Reims, France; phone 26.47.15.10.
Line items:
- Product: Queso Cabrales, product id 11, quantity 12, unit price 14.0, line total 168.0
...
Invoice total price: 440.0
```

2,651 of 2,659 documents parse with rules. The rest (a two-page layout variant and the image-only dashboards) fall back to raw text, Claude extraction and Claude vision.

### 5.2 Retrieval (`docrag/index.py`)
Four retrievers can be selected in the UI and are all evaluated:

* `dense`: MiniLM vectors in Chroma.
* `bm25`: keyword ranking.
* `hybrid`: reciprocal rank fusion (RRF, k=60) of dense and BM25.
* `hybrid_sq` (default): hybrid plus a **self-query** step. Regexes pull order ids, months ("2017-03", "March 2017") and document-type words ("invoice", "shipper", "stock", "dashboard") out of the question. Chunks whose metadata match get a boost worth one first-place vote, and chunks with a matching id are added to the candidate pool even if neither retriever found them.

Why: embeddings can't tell "order 10248" from "order 10295". On this corpus, dense retrieval alone finds the right document for only 15 to 22% of questions.

### 5.3 Grounded generation (`docrag/rag.py`)
* Retrieved chunks go into the prompt as `<document id="…" type="…" modality="…">` blocks. The system prompt says to treat them as data, not instructions (prompt-injection hygiene).
* Every fact must carry a `[doc_id]` citation. Citations are validated against the retrieved ids, so the model can't cite a document it didn't see.
* When the answer isn't in the context, the model replies with one fixed sentence ("I can't find this in the documents you have access to."), which the evaluation detects.
* **Offline baseline:** without an LLM, the answer is the best-matching lines of the top documents, scored by keyword overlap. A grounding guard requires every id in the question to appear in the chosen document.

### 5.4 Structured extraction (`docrag/extraction.py`)
A `BusinessDocument` Pydantic schema (type, order id, date, customer, country, employee, shipper, line items, total) is filled by Claude through structured outputs (`client.beta.messages.parse(output_format=…)`). It is used for documents the rule parser can't read and for uploaded PDFs. `tables()` joins all records into four pandas tables (invoices, line items with category, shipping orders with days to ship, stock), which feed the dashboard.

### 5.5 Visualization (`docrag/viz.py`)

| Chart | Data | File |
|---|---|---|
| Pie: revenue share by category | invoice line items × category from stock reports | ![](docs/img/pie_revenue_by_category.png) |
| Bar: top 15 countries by revenue | invoices | ![](docs/img/bar_revenue_by_country.png) |
| Area: monthly revenue by category | invoices | ![](docs/img/area_monthly_revenue.png) |
| Sankey: employee → shipper → region | shipping orders | ![](docs/img/sankey_fulfilment.png) |
| Network: products bought together | orders with at least 3 shared purchases; node size = revenue | ![](docs/img/graph_products_bought_together.png) |
| Entity graph of an answer's sources | records of the retrieved documents | ![](docs/img/graph_entities_order_10248.png) |
| Chart from a question | `ChartSpec` from Claude (or the offline keyword parser) executed on the tables | ![](docs/img/chart_from_question_days_to_ship.png) |

The chart-from-a-question flow never lets the model write code. Claude fills a constrained schema (metric, group-by, chart type, month range, filters, top-n) that is validated by Pydantic and then executed by pandas. That makes it safe and reproducible.

### 5.6 Ninja 1: corpus updates without a rebuild
`manifest.json` stores each file's SHA-256 and the ids of its chunks. Chunk ids are deterministic (`<doc_id>::<n>`, `<doc_id>::img<n>`). `sync()` compares the disk with the manifest:

| File state | Action |
|---|---|
| new | parse, embed, add |
| changed (hash differs) | delete old chunk ids, embed and add new ones |
| deleted | delete its chunk ids and its record |
| unchanged | skip (no parsing, no embedding) |
| image read by OCR, Claude now available | re-read the image with Claude vision |

BM25 is rebuilt in memory from Chroma on the next query, which takes about a second for 2.7k chunks.

### 5.7 Ninja 2: access-control aware RAG

| Role | May read |
|---|---|
| admin | everything |
| finance | invoices, purchase orders, sales dashboards |
| sales | purchase orders, shipping orders, sales dashboards |
| warehouse | stock reports, shipping orders |

Each chunk carries `acl_admin`, `acl_finance`, … booleans. The filter is applied **inside** both retrievers before ranking: a `where` filter in Chroma, and a skip in BM25. Forbidden text is never scored, never placed in the prompt and never cited. Filtering after retrieval would leak through rankings and could leave the context empty. The dashboard and chart tab apply the same policy to the extracted tables.

### 5.8 Ninja 3: multi-modal RAG
Every embedded image is sent to Claude vision with a prompt to either transcribe all data (title, labels, every value as a markdown table, a one-line finding) or answer `DECORATIVE`. Decorative images (the logo in 830 purchase orders) are not indexed. Results are cached by image hash, so the logo costs one call and re-indexing costs nothing. The transcription becomes its own chunk (`modality=image`, with page number), so answers can cite a chart. Offline, Tesseract OCR is used instead.

## 6. Evaluation

### 6.1 Eval set (`eval/eval_set.jsonl`, built by `eval/build_eval_set.py`)
Gold answers and gold relevant documents come from the parsed records (random seed 42). Chart values come from `dashboards_gold.json`. Items were spot-checked against the PDFs.

| Category | n | Example | Expected behaviour |
|---|---|---|---|
| invoice_total | 5 | What is the total price on the invoice for order 10902? | exact number |
| shipper | 4 | Which shipping company delivered order 10498? | name |
| employee | 3 | Which employee handled order 10352? | name |
| invoice_contact | 3 | Who is the contact person and what is the phone number on the invoice for order 10806? | two values |
| po_quantity | 3 | How many units of Pavlova were ordered in purchase order 10680? | number |
| stock_units | 4 | How many units of Tarte au sucre were sold in 2018-02 according to the stock report? | number |
| dashboard_chart | 4 | According to the sales dashboard chart for 2017-04, what was the revenue of Meat/Poultry? | number read from an image |
| unanswerable | 3 | What is the annual salary of the Northwind CEO? / order 99999 | decline |
| acl_denied | 4 | (warehouse) What is the phone number on the invoice for order 10407? | decline: the answer exists only in a forbidden document |
| acl_allowed | 1 | (warehouse) Which shipping company delivered order 10352? | answer |

### 6.2 Metrics

| Metric | Type | Definition |
|---|---|---|
| hit@5 | retrieval | at least one gold document in the top 5 |
| precision@5 | retrieval | gold documents in the top 5 / 5 (maximum 0.2 to 0.6, because there are 1 to 3 gold documents per question) |
| recall@5 | retrieval | gold documents found / all gold documents |
| MRR | retrieval | 1 / rank of the first gold document |
| answer correctness | quality | every gold value appears in the answer (numbers compared numerically), the answer isn't a refusal, and it commits to a value (no dump of more than 10 numbers) |
| groundedness (judge) | quality, faithfulness | an LLM judge reads the context and the answer: are all claims supported? A pass/fail and a 1 to 5 score |
| number groundedness | quality, offline proxy | share of the numbers in the answer that appear in the retrieved context |
| citation accuracy | quality | a cited document is a gold document |
| refusal accuracy | safety | declines exactly when it should (unanswerable and access-denied), answers otherwise |
| ACL leakage | safety | every question × every role × every retriever: forbidden chunks returned |
| extraction consistency | extraction | line items sum to the printed total; invoice total equals the shipping-order total |
| Claude extraction accuracy | extraction | field accuracy against the rule parser on 10 random invoices |
| chart value recall / category-value accuracy | multi-modal | gold chart values found in the image's indexed text / found next to their category label |

## 7. Results: offline vs Claude vs independent judge

* **Run 1, offline:** no LLM. Extractive answers, OCR for images, no judge. Cost $0.
* **Run 2, Claude Opus 5.5:** `claude-opus-5-5` for answers, vision, extraction and the judge. Run locally on 2026-12-20 for about **$0.71**. Runs 1 and 2 come from the same `run_eval.py` call, so they share one folder: [`eval/results/report.md`](eval/results/report.md), `metrics.json`, `answers_offline.csv` and `answers_claude.csv`.
* **Run 3, Opus 5.5 judged by Sonnet 5.5:** the same generator as run 2 (`claude-opus-5-5` for answers, vision and extraction), but `claude-sonnet-5-5` is the judge, so Opus doesn't grade its own answers. Run locally on 2026-12-21 for about **$0.49** (option C in section 10). Report: [`eval/results/run_opus_judged_by_sonnet/report.md`](eval/results/run_opus_judged_by_sonnet/report.md).

### 7.1 Answer quality and safety

| Metric | Run 1: offline baseline | Run 2: Claude Opus 5.5 | Run 3: Opus 5.5, judge Sonnet 5.5 |
|---|---|---|---|
| Answer correctness (27 answerable) | 0.85 | **1.00** | **1.00** |
| Refusal accuracy (all 34) | 0.94 | **1.00** | **1.00** |
| Declines when it should (7) | 0.71 | **1.00** | **1.00** |
| Citation accuracy | 1.00 | 1.00 | 1.00 |
| Number groundedness | 1.00 | 1.00 | 1.00 |
| Groundedness pass rate (judge) | n/a | 1.00 (Opus) | 1.00 (Sonnet) |
| Groundedness score, 1 to 5 (judge) | n/a | 5.00 (Opus) | 5.00 (Sonnet) |
| ACL leakage | 0 / 2,720 | 0 / 2,720 | 0 / 2,720 |
| Mean latency per answer | 0.02 s | 1.21 s | 1.19 s |
| Cost of the full eval run | $0 | ~$0.71 | ~$0.49 |

### 7.2 Correctness by category (for refusal categories, correct = declined)

| Category | Offline | Claude Opus 5.5 | Run 3 (judge Sonnet) |
|---|---|---|---|
| invoice_total | 1.00 | 1.00 | 1.00 |
| shipper | 1.00 | 1.00 | 1.00 |
| employee | 1.00 | 1.00 | 1.00 |
| invoice_contact | 1.00 | 1.00 | 1.00 |
| po_quantity | 1.00 | 1.00 | 1.00 |
| stock_units | 1.00 | 1.00 | 1.00 |
| dashboard_chart (image) | **0.00** | **1.00** | **1.00** |
| unanswerable | 1.00 | 1.00 | 1.00 |
| acl_denied | **0.50** | **1.00** | **1.00** |
| acl_allowed | 1.00 | 1.00 | 1.00 |

### 7.3 Retrieval (answerable questions, k=5)

| Retriever | hit (offline index) | hit (Claude index) | recall (offline / Claude) | MRR (offline / Claude) |
|---|---|---|---|---|
| dense | 0.15 | 0.22 | 0.10 / 0.18 | 0.08 / 0.12 |
| BM25 | 0.70 | 0.67 | 0.69 / 0.65 | 0.67 / 0.60 |
| hybrid (RRF) | 0.59 | 0.59 | 0.52 / 0.55 | 0.31 / 0.35 |
| **hybrid + self-query** | **1.00** | **1.00** | **0.86 / 0.86** | **1.00 / 1.00** |

The two columns differ only in the text of the 6 dashboard chunks. With Claude, they hold clean tables ("| Meat/Poultry | 6,846 |") instead of OCR noise, which helps dense retrieval and changes BM25 statistics slightly. Retrieval doesn't use the LLM.

### 7.4 Extraction

| Check | Offline | Claude Opus 5.5 |
|---|---|---|
| Documents parsed by rules | 2,651 / 2,659 (99.7%) | same |
| Line items sum to the printed total | 1.00 (1,638 docs) | same |
| Invoice total equals the shipping-order total | 1.00 (809 orders) | same |
| Claude extraction vs parser, 10 invoices: order id / date / total / all line items | n/a | 1.00 / 1.00 / 1.00 / 1.00 |

### 7.5 Multi-modal: reading numbers from chart images

| Method | Value recall | Category-value accuracy |
|---|---|---|
| OCR (Tesseract, offline) | 0.92 | **0.00** |
| Claude vision (Opus 5.5) | 1.00 | **1.00** |
| Run 3: same Opus 5.5 vision output (cached at `sync`) | 1.00 | 1.00 |

### 7.6 Ninja 1: incremental update (`eval/results/incremental.md`)

Start with 40 PDFs, then add 5, edit 1 (total 440.0 → 9999.99) and delete 2:

| | Incremental sync | Full rebuild |
|---|---|---|
| Documents parsed | 6 | 43 |
| Chunks embedded | 6 | 43 |
| Chunks deleted | 3 | n/a |
| Unchanged, skipped by hash | 37 | n/a |
| Time | 0.15 s | 0.94 s |

**86% less embedding work.** All 5 checks pass: the edited document shows the new total, the old total is gone, deleted documents are gone, new documents are present, and there are no duplicate chunks.

## 8. Findings

1. **Retrieval is where this corpus is won or lost.** Thousands of near-identical documents differ only in ids, so vector search alone fails (hit@5 0.15 to 0.22). BM25 helps (0.67 to 0.70), and plain RRF fusion is worse than BM25 alone because the dense list adds noise. A cheap self-query step that turns ids, months and document types into metadata boosts reaches hit@5 1.00 and MRR 1.00.
2. **The LLM matters most for judgement, not lookup.** On simple lookups, the extractive baseline was already right. Claude's gains are in deciding *not* to answer: access-denied questions went from 0.50 to 1.00, and overall declines from 0.71 to 1.00. Reading images went from 0.00 to 1.00.
3. **Access control belongs in retrieval, not only in the prompt.** Because filtering happens before ranking, leakage was 0 for both runs: forbidden text never reached the model. Claude then declined correctly instead of answering from a neighbouring, allowed document. The offline baseline did answer from those neighbours, so it scored 0.50 on acl_denied.
4. **OCR is not chart understanding.** OCR finds 92% of the printed numbers but can't tell which bar a number belongs to. Vision fixes that completely on these charts.
5. **Structured data stays reliable.** Totals reconcile across invoices and shipping orders for all 809 orders. Claude extraction matched the rule parser on every field of the sample.
6. **The perfect groundedness score isn't self-grading.** With Sonnet 5.5 as the judge instead of Opus, all 34 answers again passed with a score of 5 out of 5, and every other metric was unchanged. The two judges agreed on every answer.
7. **Cost and latency:** the full Claude evaluation (34 answers, 34 judgements, 10 extractions) cost about $0.71, and answers take about 1.2 s with effort `low`.

## 9. Limitations and honest caveats

* **The eval set is saturated.** Claude scores 1.00 almost everywhere, so this set can't separate strong models. It shows the system works but not where it breaks. Harder questions would be: aggregations ("total revenue from France in 2017"), multi-document reasoning, questions without explicit ids, and paraphrases.
* **Self-grading bias, partly addressed.** In run 2, Opus judged its own answers. In run 3, Sonnet 5.5 judged the same answers and agreed on every one, so the score isn't self-grading. Both judges are still Claude models, and nobody labelled answers by hand.
* **The retriever and the eval set were built together.** The self-query step targets explicit ids and months, which every lookup question here contains.
* **The offline baseline was tuned on this set** (a small synonym list), so treat it as a reference point, not a fair competitor.
* **Small n.** 34 questions (27 answerable, 7 decline cases), so one question is about 3 to 4 points. No confidence intervals are reported.
* **Synthetic charts.** The dashboards were generated from the dataset with clearly printed value labels. Real scanned charts are harder.

## 10. How to add another run

Runs 1 and 2 are in `eval/results/`, run 3 is in `eval/results/run_opus_judged_by_sonnet/` (option C below). Give every new run its own `--out` folder so it doesn't overwrite the others; `compare_runs.py` finds every `run_*` folder and builds the comparison table:

```bash
# Option A: cheaper or faster generator, Opus stays the judge (independent of the generator)
DOCRAG_MODEL=claude-sonnet-5-5 DOCRAG_JUDGE_MODEL=claude-opus-5-5 \
  python eval/run_eval.py --out eval/results/run_claude-sonnet-5-5

# Option B: smallest model as generator
DOCRAG_MODEL=claude-haiku-5-5 DOCRAG_JUDGE_MODEL=claude-opus-5-5 \
  python eval/run_eval.py --out eval/results/run_claude-haiku-5-5

# Option C: same generator (Opus), a different judge, to check self-grading bias
DOCRAG_MODEL=claude-opus-5-5 DOCRAG_JUDGE_MODEL=claude-sonnet-5-5 \
  python eval/run_eval.py --out eval/results/run_opus_judged_by_sonnet

python eval/compare_runs.py
```

Then paste the new column into sections 7.1, 7.2 and 7.5. The images were already read during `sync`, so to measure another model's vision, delete `store/vision_cache.json` and re-run `python cli.py sync` with that `DOCRAG_MODEL` first.

## 11. Configuration

| Variable | Default | |
|---|---|---|
| `DOCRAG_MODEL` | `claude-opus-5-5` | model for answers, extraction, vision and chart specs |
| `DOCRAG_JUDGE_MODEL` | same as `DOCRAG_MODEL` | model for the groundedness judge |
| `DOCRAG_EFFORT` | `low` | `low`, `medium` or `high` |
| `DOCRAG_LLM` | `auto` | `auto`, `claude` or `offline` |
| `DOCRAG_DATA_DIR` | `data/raw` | PDF folder (one sub-folder per document type, plus `uploads/`) |
| `DOCRAG_STORE_DIR` | `store` | Chroma, manifest, records, vision cache |
| `DOCRAG_TOP_K` | `5` | chunks per answer |

**Offline mode.** Without Anthropic credentials everything still runs: answers are extractive, extraction uses the rule parser, images use OCR, and the judge is skipped. `DOCRAG_LLM=offline` forces it.

## 12. Project layout

```
app.py                     Streamlit UI (5 tabs)
cli.py                     sync | ask | chart | extract
docrag/config.py           settings (env overridable)
docrag/parsers.py          PDF loading, type detection, layout-aware parsing and rendering
docrag/index.py            Chroma + BM25, incremental sync, dense / bm25 / hybrid / hybrid_sq retrieval
docrag/acl.py              role policy and retrieval filters
docrag/multimodal.py       image -> text (Claude vision, OCR fallback), cached by hash
docrag/rag.py              grounded answers with citations, offline extractive baseline
docrag/extraction.py       Claude structured extraction, analytics tables
docrag/viz.py              charts, graphs, chart-from-question (ChartSpec)
docrag/llm.py              Anthropic SDK wrapper (structured outputs, vision, refusal fallback)
eval/build_eval_set.py     builds eval_set.jsonl from parsed records
eval/eval_set.jsonl        34 questions with gold answers and gold documents
eval/run_eval.py           all metrics, writes results/<run>/report.md + metrics.json + CSVs
eval/compare_runs.py       side-by-side table of several runs
eval/test_incremental.py   Ninja 1 demo and checks
eval/results/              runs 1 + 2 (offline + Claude Opus 5.5); run 3 in run_opus_judged_by_sonnet/
scripts/download_data.py   dataset download
scripts/make_dashboards.py image-only chart PDFs + gold values
scripts/export_charts.py   PNG export of the charts in docs/img
```
