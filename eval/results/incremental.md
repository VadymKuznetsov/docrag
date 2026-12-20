# Corpus update without rebuilding the vector DB

Start: 40 PDFs indexed. Changes: 5 added, 1 edited (total 440.0 -> 9999.99), 2 deleted.

| | incremental sync | full rebuild |
|---|---|---|
| documents parsed | 6 | 43 |
| chunks embedded | 6 | 43 |
| chunks deleted | 3 | - |
| unchanged (skipped by hash) | 37 | - |
| seconds | 0.15 | 0.98 |

Embedding work saved: **86%**.

Checks: edited_doc_shows_new_total = PASS, edited_doc_old_total_gone = PASS, deleted_docs_not_in_index = PASS, new_docs_in_index = PASS, no_duplicate_chunks = PASS
