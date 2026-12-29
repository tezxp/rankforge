"""Stage-1 / stage-2 score blending: tuning, offline reranking and serving must agree."""
import json
import shutil

import numpy as np
import pytest

from rankforge.api import SearchEngine
from rankforge.data import Corpus, Query
from rankforge.evaluate import dense_scores, rerank, tune_blend_weight

CORPUS = Corpus(["a", "b", "c"], ["ta", "tb", "tc"], [0, 1, 2])
QUERY = [Query("q", "x", 0, "a", {"a"})]
STAGE1 = {"q": ["a", "b", "c"]}
SIMS = {"q": {"a": 0.9, "b": 0.5, "c": 0.1}}


def bad_reranker(_, docs):
    return np.array([{"ta": 0.0, "tb": 1.0, "tc": 0.5}[d] for d in docs])


def test_blend_restores_stage1_order_when_the_reranker_is_wrong():
    assert rerank(STAGE1, QUERY, CORPUS, bad_reranker, 3)["q"] == ["b", "c", "a"]
    assert rerank(STAGE1, QUERY, CORPUS, bad_reranker, 3, SIMS, 10.0)["q"] == ["a", "b", "c"]


def test_tuning_finds_a_useful_weight():
    w, curve = tune_blend_weight(STAGE1, SIMS, QUERY, CORPUS, bad_reranker, 3)
    assert w > 0 and curve[w] == 1.0 and curve[0.0] == pytest.approx(1 / 3)


def test_dense_scores_match_embeddings():
    s = dense_scores(np.array([[1.0, 0.0]]), np.array([[0.9, 0], [0.5, 0], [0.1, 0]]), STAGE1, QUERY, CORPUS, 2)
    assert s == {"q": {"a": 0.9, "b": 0.5}}


def test_served_order_uses_the_blend_weight(artifacts, tmp_path):
    art = shutil.copytree(artifacts, tmp_path / "bundle")
    cfg = json.loads((art / "serving.json").read_text())
    (art / "serving.json").write_text(json.dumps({**cfg, "blend_weight": 25.0}))
    hits = SearchEngine(art, "fp32").search("login crashes on linux", 10, 20)["results"]
    for h in hits:
        assert h.score == pytest.approx(h.rerank_score + 25.0 * h.bi_score, abs=1e-4)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
