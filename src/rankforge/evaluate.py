"""Ranking metrics and the four-system ablation (BM25 / zero-shot / fine-tuned / two-stage)."""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

from .data import BM25Index, Corpus, Query


# --------------------------------------------------------------------------- metrics
def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    for i, d in enumerate(ranked[:k]):
        if d in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG with log2 discount."""
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


METRICS: dict[str, Callable[[Sequence[str], set[str]], float]] = {
    "MRR@10": lambda r, rel: mrr_at_k(r, rel, 10),
    "Recall@5": lambda r, rel: recall_at_k(r, rel, 5),
    "Recall@10": lambda r, rel: recall_at_k(r, rel, 10),
    "nDCG@10": lambda r, rel: ndcg_at_k(r, rel, 10),
}


def evaluate_rankings(rankings: dict[str, list[str]], queries: Sequence[Query]) -> dict[str, float]:
    out = {}
    for name, fn in METRICS.items():
        out[name] = float(np.mean([fn(rankings[q.qid], q.relevant) for q in queries]))
    return out


# --------------------------------------------------------------------------- systems
def rank_bm25(bm25: BM25Index, queries: Sequence[Query], k: int = 100) -> dict[str, list[str]]:
    return {q.qid: [d for d, _ in bm25.search(q.text, k)] for q in queries}


def rank_dense(q_emb: np.ndarray, d_emb: np.ndarray, queries: Sequence[Query], corpus: Corpus,
               k: int = 100) -> dict[str, list[str]]:
    sims = q_emb @ d_emb.T
    k = min(k, sims.shape[1])
    top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    out = {}
    for row, q in enumerate(queries):
        idx = top[row][np.argsort(-sims[row, top[row]], kind="stable")]
        out[q.qid] = [corpus.doc_ids[i] for i in idx]
    return out


def rerank(first_stage: dict[str, list[str]], queries: Sequence[Query], corpus: Corpus,
           score_fn: Callable[[str, list[str]], np.ndarray], k: int,
           stage1_scores: dict[str, dict[str, float]] | None = None,
           blend_weight: float = 0.0) -> dict[str, list[str]]:
    """Rerank the top-k stage-1 candidates; anything below k keeps its stage-1 order.

    With `stage1_scores`, candidates are ordered by ``rerank score + blend_weight * cosine``."""
    out = {}
    for q in queries:
        cands = first_stage[q.qid][:k]
        scores = score_fn(q.text, [corpus.texts[corpus.index[d]] for d in cands])
        if stage1_scores is not None:
            scores = scores + blend_weight * np.array([stage1_scores[q.qid][d] for d in cands])
        order = np.argsort(-scores, kind="stable")
        out[q.qid] = [cands[i] for i in order] + first_stage[q.qid][k:]
    return out


BLEND_GRID = (0.0, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0, 200.0)


def dense_scores(q_emb: np.ndarray, d_emb: np.ndarray, rankings: dict[str, list[str]],
                 queries: Sequence[Query], corpus: Corpus, k: int) -> dict[str, dict[str, float]]:
    """Cosine similarity of each query's top-k candidates."""
    return {q.qid: {d: float(q_emb[i] @ d_emb[corpus.index[d]]) for d in rankings[q.qid][:k]}
            for i, q in enumerate(queries)}


def tune_blend_weight(first_stage: dict[str, list[str]], stage1_scores: dict[str, dict[str, float]],
                      queries: Sequence[Query], corpus: Corpus,
                      score_fn: Callable[[str, list[str]], np.ndarray], k: int) -> tuple[float, dict]:
    """Pick the stage-1 weight with the best MRR@10 on held-out queries (never the test split)."""
    cache = {q.qid: score_fn(q.text, [corpus.texts[corpus.index[d]] for d in first_stage[q.qid][:k]])
             for q in queries}
    curve = {}
    for w in BLEND_GRID:
        ranked = {}
        for q in queries:
            cands = first_stage[q.qid][:k]
            s = cache[q.qid] + w * np.array([stage1_scores[q.qid][d] for d in cands])
            ranked[q.qid] = [cands[i] for i in np.argsort(-s, kind="stable")]
        curve[w] = evaluate_rankings(ranked, queries)["MRR@10"]
    return max(curve, key=curve.get), curve


def format_table(results: dict[str, dict[str, float]]) -> str:
    cols = list(METRICS)
    width = max(len(n) for n in results) + 2
    lines = ["| " + "System".ljust(width) + " | " + " | ".join(c.rjust(9) for c in cols) + " |",
             "|" + "-" * (width + 2) + "|" + "|".join("-" * 11 for _ in cols) + "|"]
    for name, m in results.items():
        lines.append("| " + name.ljust(width) + " | "
                     + " | ".join(f"{m[c]:.4f}".rjust(9) for c in cols) + " |")
    return "\n".join(lines)
