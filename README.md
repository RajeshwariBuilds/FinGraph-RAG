# FinGraph-RAG

A retrieval-augmented pipeline for questions about SEC 10-K filings, built step by step on
Apple's FY2023 10-K. It finds the right table in an 80-page filing, ranks candidates with a
cross-encoder, and produces a short audit memo whose figures are checked against the source page.

Status: work in progress. Retrieval, reranking, and the agent graph work. The fine-tuned SLM,
API, and Ragas evaluation are planned (see Roadmap).

## What works

- **Table-aware ingestion:** pdfplumber extracts tables to Markdown. Each page is a parent
  chunk; each table row is a child chunk (row text + table context).
- **Hybrid retrieval:** dense search (BAAI/bge-small-en-v1.5, Qdrant local mode) plus BM25,
  fused with Reciprocal Rank Fusion (k=60). Matches on child rows, returns the parent page.
- **Cross-encoder reranking:** BAAI/bge-reranker-large rescored the fused candidates.
- **LangGraph agent:** retrieve -> grade -> (deeper search if relevance is low, max 2 retries)
  -> extract -> critic.
- **Rule-based extraction + critic:** pulls net sales, gross margin and R&D from table rows,
  computes margin % and YoY change itself, and checks each figure appears verbatim on the cited page.

## Results

All numbers below come from my own hand-written test questions on one filing. "Hit@k" means the
correct figure appears in the top-k returned pages.

**Retrieval, 30 questions (dense vs hybrid):**

| Method | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| Dense only | 0.37 | 0.57 | 0.67 | 0.47 |
| Hybrid (dense + BM25 + RRF) | 0.37 | 0.77 | 0.97 | 0.58 |

**Reranking, 10 held-out questions (train/test split of the same 30):**

| Method | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| Hybrid | 0.4 | 0.7 | 1.0 | 0.61 |
| Hybrid + pretrained bge-reranker-large | 1.0 | 1.0 | 1.0 | 1.0 |
| Hybrid + my fine-tuned reranker (111 pairs, 3 epochs) | 0.9 | 1.0 | 1.0 | 0.95 |

I fine-tuned the reranker on 111 pairs (31 positive, 80 hard negative) built from the training
questions. It did not beat the pretrained model, so the pipeline uses the pretrained one. The
difference is one question out of ten, so it is within noise.

**Agent output** for "Analyze Apple's FY2023 vs FY2022 gross margin variance and R&D growth":

```
Gross margin: 43.31% (FY2022) -> 44.13% (FY2023), change +82 bps.
R&D expense: $26,251M -> $29,915M, growth +14.0%.
grounded: True
```

These match the 10-K: 169,148 / 383,285 and 170,782 / 394,328 for margin; 29,915 vs 26,251 for R&D.

## Known limitations

- Small evaluation sets (30 and 10 questions, one filing). Differences of one question are noise.
- Test questions ask for specific figures, which favours keyword search.
- Hit@k only checks that the number appears on a returned page, not that the answer is correct.
- Hybrid retrieval misses some chunks because only the top 20 candidates from each list are fused
  (for example, total assets on the balance sheet).
- Parsed tables often lack year headers, so a row chunk does not always say which year each
  number belongs to.
- The relevance grader gives low scores to long analytical questions (score 0.002 on the audit
  query), so the fallback loop fires when it does not need to.
- Extraction is rule-based and only covers net sales, gross margin and R&D.

## Differences from the original blueprint

- `bge-small-en-v1.5` (384 dim) instead of a large embedding model, to fit a 6 GB laptop and free Colab.
- Qdrant local mode instead of Docker; no Langfuse yet.
- Reranker training uses a plain PyTorch loop instead of `CrossEncoder.fit`.
- The "fallback" retries with a larger candidate pool; it does not call the SEC EDGAR API.
- All metrics in this README were measured by me; none are copied from the blueprint.

## Roadmap

- [x] Table-aware parsing and parent-child chunking
- [x] Hybrid retrieval (dense + BM25 + RRF) and evaluation
- [x] Reranker experiment (pretrained vs fine-tuned)
- [x] LangGraph agent with grading, retry cap, extraction and critic
- [ ] QLoRA fine-tune of Llama-3.1-8B for table to JSON extraction
- [ ] FastAPI endpoint with streaming
- [ ] Ragas evaluation
- [ ] Improve grader for long questions

## Data and setup

- Data: Apple FY2023 Form 10-K from SEC EDGAR (not included in the repo).
- Runs on Google Colab (free tier). See `notebooks/fingraph_rag_colab.ipynb`.
- Python 3.12 for local work; PyTorch-based steps run on Colab.
