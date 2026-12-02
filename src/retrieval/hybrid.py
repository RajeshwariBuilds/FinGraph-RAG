import math
import re

from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:,[0-9]+)*", text.lower())


def sigmoid(x):
    x = max(-30.0, min(30.0, x))
    return 1 / (1 + math.exp(-x))


def rrf(dense_ids, sparse_ids, k=60):
    """Reciprocal Rank Fusion: combine two ranked lists using ranks only."""
    scores = {}
    for rank, doc_id in enumerate(dense_ids):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    for rank, doc_id in enumerate(sparse_ids):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True), scores


class Retriever:
    """Hybrid (dense + BM25 + RRF) retrieval over child chunks, optional reranking,
    returning parent pages."""

    def __init__(self, children, parents, embed_model, client,
                 collection="sec_chunks", rerank_fn=None):
        self.children = children
        self.parents = parents
        self.child_by_id = {c["child_id"]: c for c in children}
        self.model = embed_model
        self.client = client
        self.collection = collection
        self.rerank_fn = rerank_fn
        self.bm25 = BM25Okapi([tokenize(c["content"]) for c in children])

    def fused_children(self, query, pool=20):
        qv = self.model.encode(query, normalize_embeddings=True).tolist()
        hits = self.client.search(collection_name=self.collection,
                                  query_vector=qv, limit=pool)
        dense_ids = [h.id for h in hits]
        s = self.bm25.get_scores(tokenize(query))
        top_idx = sorted(range(len(s)), key=lambda i: s[i], reverse=True)[:pool]
        sparse_ids = [self.children[i]["child_id"] for i in top_idx]
        ranked, _ = rrf(dense_ids, sparse_ids)
        return [self.child_by_id[cid] for cid in ranked]

    def retrieve_scored(self, query, pool=15, top_k=5):
        cands = self.fused_children(query, pool=pool)[:pool]
        logits = self.rerank_fn(query, [c["content"] for c in cands])
        order = sorted(range(len(cands)), key=lambda i: logits[i], reverse=True)
        docs, seen = [], set()
        for i in order:
            pid = cands[i]["parent_id"]
            if pid in seen:
                continue
            seen.add(pid)
            docs.append({
                "page": cands[i]["page"],
                "content": self.parents[pid]["content"],
                "score": round(sigmoid(logits[i]), 3),
            })
            if len(docs) == top_k:
                break
        return docs
