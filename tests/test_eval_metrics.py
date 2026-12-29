import math

import numpy as np
import pytest

from rankforge.data import Corpus, Query
from rankforge.evaluate import (evaluate_rankings, format_table, mrr_at_k, ndcg_at_k, rank_dense,
                                recall_at_k, rerank)

RANKED = ["a", "x", "b", "y", "z", "c"]
REL = {"a", "b", "c"}


def test_recall_at_k():
    assert recall_at_k(RANKED, REL, 1) == pytest.approx(1 / 3)
    assert recall_at_k(RANKED, REL, 5) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, REL, 10) == pytest.approx(1.0)
    assert recall_at_k(RANKED, set(), 5) == 0.0


def test_mrr_at_k():
    assert mrr_at_k(["x", "a"], {"a"}, 10) == pytest.approx(0.5)
    assert mrr_at_k(["a"], {"a"}, 10) == 1.0
    assert mrr_at_k(["x"] * 10 + ["a"], {"a"}, 10) == 0.0  # beyond cutoff


def test_ndcg_at_k_hand_computed():
    dcg = 1 / math.log2(2) + 1 / math.log2(4) + 1 / math.log2(7)
    idcg = 1 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, REL, 10) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["a", "b", "c"], REL, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], REL, 10) == 0.0


def test_ndcg_cutoff_limits_ideal():
    # one relevant in position 1, k=1 -> perfect even though 3 relevant exist
    assert ndcg_at_k(["a", "b"], REL, 1) == pytest.approx(1.0)


def test_evaluate_rankings_averages_over_queries():
    qs = [Query("q1", "t", 0, "a", {"a"}), Query("q2", "t", 1, "b", {"b"})]
    m = evaluate_rankings({"q1": ["a"], "q2": ["x", "b"]}, qs)
    assert m["MRR@10"] == pytest.approx(0.75)
    assert m["Recall@5"] == pytest.approx(1.0)


def test_rank_dense_and_rerank():
    corpus = Corpus(["d0", "d1", "d2"], ["zero", "one", "two"], [0, 1, 2])
    qs = [Query("q", "one", 1, "d1", {"d1"})]
    d_emb = np.eye(3, dtype=np.float32)
    q_emb = np.array([[0.1, 0.2, 0.9]], dtype=np.float32)
    first = rank_dense(q_emb, d_emb, qs, corpus)
    assert first["q"] == ["d2", "d1", "d0"]
    # reranker that loves "one": d1 moves to the top, tail order preserved
    out = rerank(first, qs, corpus, lambda q, docs: np.array([d == "one" for d in docs], float), k=2)
    assert out["q"] == ["d1", "d2", "d0"]


def test_format_table_contains_all_systems():
    t = format_table({"BM25": {"MRR@10": .1, "Recall@5": .2, "Recall@10": .3, "nDCG@10": .4}})
    assert "BM25" in t and "0.4000" in t and t.count("|") > 8
