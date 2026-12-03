# FinGraph-RAG

A retrieval-augmented pipeline for questions about SEC 10-K filings, built step by step on
Apple's FY2023 10-K (80 pages). It finds the right table, reranks candidates with a
cross-encoder, and produces a short audit memo whose figures are checked against the source page.
It also includes a separate experiment: a LoRA-fine-tuned Llama-3.1-8B that converts table rows
to JSON.

All numbers in this README were measured by me on small, hand-built test sets (see Known limitations).

## How it works (one example)

Question: "How did Apple's gross margin and R&D spending change from FY2022 to FY2023?"

1. Search the 10-K table rows (by meaning and by exact words) and combine the two rankings.
2. Rerank the candidates with a cross-encoder.
3. Grade the result; if relevance is low, search deeper (max 2 retries).
4. Extract net sales, gross margin and R&D from the table rows; compute margin % and growth in code.
5. Check that each figure appears on the cited page.
6. Return a short memo: gross margin 43.31% -> 44.13% (+82 bps), R&D +14.0%.

## Pipeline

1. **Table-aware ingestion:** pdfplumber extracts tables to Markdown. Each page is a parent
   chunk; each table row is a child chunk.
2. **Hybrid retrieval:** dense search (BAAI/bge-small-en-v1.5, Qdrant local mode) + BM25,
   fused with Reciprocal Rank Fusion (k=60). Matches on child rows, returns the parent page.
3. **Reranking:** BAAI/bge-reranker-large (pretrained) rescoring the fused candidates.
4. **LangGraph agent:** retrieve -> grade -> (deeper search if relevance < 0.60, max 2 retries)
   -> extract -> critic.
5. **Rule-based extraction + critic:** pulls net sales, gross margin and R&D from table rows,
   computes margin % and YoY change itself, and checks that each figure appears verbatim on the
   cited page.
6. **Streaming API:** FastAPI endpoint (`/api/v1/audit/stream`) that streams one event per
   graph node (server-sent events).

## Results

**Retrieval, 30 questions (dense vs hybrid).** Hit@k = the correct figure appears in the
top-k returned pages.

| Method | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| Dense only | 0.37 | 0.57 | 0.67 | 0.47 |
| Hybrid (dense + BM25 + RRF) | 0.37 | 0.77 | 0.97 | 0.58 |

**Reranking, 10 held-out questions** (20 train / 10 test split of the same 30):

| Method | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| Hybrid | 0.4 | 0.7 | 1.0 | 0.61 |
| Hybrid + pretrained bge-reranker-large | 1.0 | 1.0 | 1.0 | 1.0 |
| Hybrid + my fine-tuned reranker (111 pairs, 3 epochs) | 0.9 | 1.0 | 1.0 | 0.95 |

I fine-tuned the reranker on 111 pairs (31 positive, 80 hard negative). It did not beat the
pretrained model, so the pipeline uses the pretrained one. The difference is one question out
of ten, so it is within noise.

**SLM table-to-JSON experiment** (Llama-3.1-8B-Instruct, 4-bit, LoRA r=16, 68 training examples,
3 epochs; test = 41 examples from 15 pages not used in training):

| Model | Valid JSON in expected schema | Exact match | Row accuracy |
|---|---|---|---|
| Base model (adapter off) | 0.0 | 0.0 | 0.0 |
| Fine-tuned | 1.0 | 0.71 | 0.75 |

The base model returned JSON in a different format (fenced, different keys), so it scores 0.0
under the strict schema check; this mostly measures format adherence, not extraction ability.
The fine-tuned model is not part of the agent pipeline (the agent uses rule-based extraction).

**Agent output** for "Analyze Apple's FY2023 vs FY2022 gross margin variance and R&D growth":

```
Gross margin: 43.31% (FY2022) -> 44.13% (FY2023), change +82 bps.
R&D expense: $26,251M -> $29,915M, growth +14.0%.
grounded: True
```

These match the 10-K (169,148 / 383,285 and 170,782 / 394,328 for margin; 29,915 vs 26,251 for R&D).

## Streaming API example

Events from `/api/v1/audit/stream` (one per graph node), from a real run in Colab
(about one second on a GPU; page lists shortened here):

```
data: {"step": "START", "msg": "Query received"}
data: {"step": "RETRIEVE", "t": 0.1, "pages": [26, 31, 76, 38, 44]}
data: {"step": "GRADE_DOCS", "t": 0.1, "relevance_score": 0.002}
data: {"step": "FALLBACK", "t": 0.1, "new_pool": 35}
...
data: {"step": "EXTRACT", "t": 1.1, "missing": []}
data: {"step": "SYNTHESIZE", "t": 1.1, "grounded": true}
data: {"step": "DONE", "grounded": true, "result": "FINANCIAL AUDIT MEMORANDUM ...", "seconds": 1.1}
```

The low relevance score and the fallback steps are the known grader limitation described below.

## Known limitations

- Small test sets (30, 10 and 41 examples; one filing). Differences of one question are noise,
  and the 41 SLM test examples overlap and come from only 15 pages.
- Retrieval test questions ask for specific figures, which favours keyword search.
- Hit@k only checks that the number appears on a returned page, not that an answer is correct.
- Hybrid retrieval fuses only the top 20 candidates from each list, so some chunks are missed
  (for example total assets on the balance sheet).
- Parsed tables often lack year headers, so a row chunk does not always say which year each
  number belongs to.
- The relevance grader scores long analytical questions very low (0.002 on the audit query), so
  the fallback loop fires when it is not needed. The answer was still correct.
- Rule-based extraction only covers net sales, gross margin and R&D.
- SLM training data only contains whole numbers >= 1000; decimals (EPS, share prices) are not
  extracted. The SLM training data is generated by rules, so the model learns those rules.
- The API runs inside a Colab notebook only; it is not deployed (no Docker or cloud).

## Differences from the original blueprint

- `bge-small-en-v1.5` (384-dim) instead of a large embedding model, to fit a 6 GB laptop and free Colab.
- Qdrant local mode instead of Docker; no Langfuse.
- Plain PyTorch training loops for the reranker and the LoRA run instead of `CrossEncoder.fit` / `SFTTrainer`.
- The "fallback" retries with a larger candidate pool; it does not call the SEC EDGAR API.
- The agent's extraction is rule-based rather than the fine-tuned SLM.
- No Ragas evaluation (its default judge is a paid API); I use my own Hit@k, exact-match and
  grounded-figure checks instead.
- All metrics were measured by me; none are copied from the blueprint.

## Repository

- `src/ingestion/table_parser.py` - table-aware parsing and parent-child chunking
- `src/retrieval/hybrid.py` - hybrid retriever with RRF and reranking
- `src/agents/graph.py` - LangGraph agent (grade, fallback, extract, critic)
- `src/api/main.py` - FastAPI streaming endpoint
- `fingraph_rag_clean.ipynb` - full pipeline, evaluation and streaming API (run on Colab)
- `fingraph_reranker_training.ipynb`, `fingraph_slm_training.ipynb` - reranker and LoRA training
- `fingraph_rag.ipynb` - earlier working notebook (retrieval experiments), kept for history

## Run

The pipeline runs on Google Colab (free tier). It does not run on my local laptop because
PyTorch is blocked there.

1. Open `fingraph_rag_clean.ipynb` in Colab.
2. Run the cells in order (do not use "Run all").

Note: the notebooks currently read pre-built chunks (`children.json`, `parents.json`) from my
Google Drive, so they will not run for others as-is. A self-contained version that builds
everything from the PDF is planned.

Data: Apple FY2023 Form 10-K from SEC EDGAR (not included).

## Roadmap

- [x] Table-aware parsing and parent-child chunking
- [x] Hybrid retrieval (dense + BM25 + RRF) and evaluation
- [x] Reranker experiment (pretrained vs fine-tuned)
- [x] LangGraph agent with grading, retry cap, extraction and critic
- [x] LoRA fine-tune of Llama-3.1-8B for table to JSON
- [x] Streaming API (Colab only)
- [ ] Self-contained demo notebook (builds the index from the PDF) with a simple Gradio interface
- [ ] Better relevance grader for long questions
- [ ] Deployment (Docker) and more filings
