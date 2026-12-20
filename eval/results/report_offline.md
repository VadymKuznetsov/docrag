# DocRAG evaluation report

Mode: **offline** (no Claude credentials: generation uses the extractive baseline, images use OCR, the LLM judge is skipped)
Eval set: 34 questions in 10 categories, k=5.

## 1. Retrieval quality (answerable questions)

| mode | hit | precision | recall | mrr |
|---|---|---|---|---|
| dense | 0.15 | 0.03 | 0.10 | 0.08 |
| bm25 | 0.70 | 0.18 | 0.69 | 0.67 |
| hybrid | 0.59 | 0.13 | 0.52 | 0.31 |
| hybrid_sq | 1.00 | 0.21 | 0.86 | 1.00 |

hybrid_sq per question category:

| category | hit | recall | mrr |
|---|---|---|---|
| acl_allowed | 1.00 | 1.00 | 1.00 |
| dashboard_chart | 1.00 | 1.00 | 1.00 |
| employee | 1.00 | 1.00 | 1.00 |
| invoice_contact | 1.00 | 1.00 | 1.00 |
| invoice_total | 1.00 | 0.50 | 1.00 |
| po_quantity | 1.00 | 0.56 | 1.00 |
| shipper | 1.00 | 1.00 | 1.00 |
| stock_units | 1.00 | 1.00 | 1.00 |

## 2. Answer quality

| metric | offline |
|---|---|
| answer_correctness (answerable) | 0.85 |
| refusal_accuracy (all) | 0.94 |
| declines_when_it_should | 0.71 |
| citation_accuracy | 1.00 |
| number_groundedness | 1.00 |
| mean_latency_s | 0.05 |

Answer correctness per category (for refusal categories, correct = declined):

| category | offline |
|---|---|
| acl_allowed | 1.00 |
| acl_denied | 0.50 |
| dashboard_chart | 0.00 |
| employee | 1.00 |
| invoice_contact | 1.00 |
| invoice_total | 1.00 |
| po_quantity | 1.00 |
| shipper | 1.00 |
| stock_units | 1.00 |
| unanswerable | 1.00 |

## 3. Safety: access-control leakage

Every question was run under every role (admin, finance, sales, warehouse) with every retriever: 2720 retrieved chunks checked, **0 forbidden** (leakage rate 0.00%).

## 4. Extraction quality

```json
{
 "documents": 2659,
 "parsed_by_rules": 2651,
 "parse_rate": 0.9969913501316284,
 "line_items_sum_to_total": 1.0,
 "invoice_equals_shipping_total": 1.0
}
```

## 5. Multi-modal: numbers read from chart images

Method: ocr. Value recall 0.92, category-value pair accuracy 0.00.

| dashboard | method | value_recall | pair_accuracy |
|---|---|---|---|
| dashboard_2017-01 | ocr | 0.75 | 0.00 |
| dashboard_2017-02 | ocr | 0.88 | 0.00 |
| dashboard_2017-03 | ocr | 1.00 | 0.00 |
| dashboard_2017-04 | ocr | 0.88 | 0.00 |
| dashboard_2017-05 | ocr | 1.00 | 0.00 |
| dashboard_2017-06 | ocr | 1.00 | 0.00 |
