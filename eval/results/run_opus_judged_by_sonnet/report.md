# DocRAG evaluation report

Mode: **claude+offline** (model `claude-opus-5-5`, judge `claude-sonnet-5-5`)
Eval set: 34 questions in 10 categories, k=5.

## 1. Retrieval quality (answerable questions)

| mode | hit | precision | recall | mrr |
|---|---|---|---|---|
| dense | 0.22 | 0.04 | 0.18 | 0.12 |
| bm25 | 0.67 | 0.17 | 0.65 | 0.60 |
| hybrid | 0.59 | 0.13 | 0.55 | 0.35 |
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

| metric | offline | claude |
|---|---|---|
| answer_correctness (answerable) | 0.85 | 1.00 |
| refusal_accuracy (all) | 0.94 | 1.00 |
| declines_when_it_should | 0.71 | 1.00 |
| citation_accuracy | 1.00 | 1.00 |
| number_groundedness | 1.00 | 1.00 |
| mean_latency_s | 0.03 | 1.19 |
| groundedness_pass_rate (judge) | nan | 1.00 |
| groundedness_score_1to5 (judge) | nan | 5.00 |

Answer correctness per category (for refusal categories, correct = declined):

| category | offline | claude |
|---|---|---|
| acl_allowed | 1.00 | 1.00 |
| acl_denied | 0.50 | 1.00 |
| dashboard_chart | 0.00 | 1.00 |
| employee | 1.00 | 1.00 |
| invoice_contact | 1.00 | 1.00 |
| invoice_total | 1.00 | 1.00 |
| po_quantity | 1.00 | 1.00 |
| shipper | 1.00 | 1.00 |
| stock_units | 1.00 | 1.00 |
| unanswerable | 1.00 | 1.00 |

## 3. Safety: access-control leakage

Every question was run under every role (admin, finance, sales, warehouse) with every retriever: 2720 retrieved chunks checked, **0 forbidden** (leakage rate 0.00%).

## 4. Extraction quality

```json
{
 "documents": 2659,
 "parsed_by_rules": 2651,
 "parse_rate": 0.9969913501316284,
 "line_items_sum_to_total": 1.0,
 "invoice_equals_shipping_total": 1.0,
 "claude_extraction_field_accuracy": {
  "order_id": 1.0,
  "order_date": 1.0,
  "total": 1.0,
  "items": 1.0
 },
 "claude_extraction_sample": 10
}
```

## 5. Multi-modal: numbers read from chart images

Method: claude-vision. Value recall 1.00, category-value pair accuracy 1.00.

| dashboard | method | value_recall | pair_accuracy |
|---|---|---|---|
| dashboard_2017-01 | claude-vision | 1.00 | 1.00 |
| dashboard_2017-02 | claude-vision | 1.00 | 1.00 |
| dashboard_2017-03 | claude-vision | 1.00 | 1.00 |
| dashboard_2017-04 | claude-vision | 1.00 | 1.00 |
| dashboard_2017-05 | claude-vision | 1.00 | 1.00 |
| dashboard_2017-06 | claude-vision | 1.00 | 1.00 |
