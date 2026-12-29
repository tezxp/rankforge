import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rankforge.api import SearchEngine, create_app


@pytest.fixture(scope="module")
def client(artifacts):
    return TestClient(create_app(artifacts, "int8"))


def test_health(client, synthetic):
    corpus, *_ = synthetic
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body == {"status": "ok", "precision": "int8", "documents": len(corpus)}


def test_search_returns_ranked_results_with_latency_breakdown(client):
    r = client.post("/search", json={"query": "login crashes on linux", "top_k": 5, "rerank_k": 20})
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 5
    lat = body["latency_ms"]
    for key in ("stage1_encode_ms", "stage1_retrieve_ms", "stage2_rerank_ms", "total_ms"):
        assert key in lat and lat[key] >= 0
    assert lat["total_ms"] >= lat["stage1_encode_ms"]
    scores = [h["rerank_score"] for h in body["results"]]
    assert all(s is not None for s in scores)
    assert scores == sorted(scores, reverse=True)  # reranked order
    assert len({h["doc_id"] for h in body["results"]}) == 5


def test_search_without_reranking_is_bi_encoder_order(client):
    r = client.post("/search", json={"query": "cache leaks on docker", "top_k": 8, "rerank_k": 0})
    body = r.json()
    assert "stage2_rerank_ms" not in body["latency_ms"]
    sims = [h["bi_score"] for h in body["results"]]
    assert sims == sorted(sims, reverse=True)
    assert all(h["rerank_score"] is None for h in body["results"])


@pytest.mark.parametrize("payload", [{"query": ""}, {"query": "   "}, {"query": "x", "top_k": 0},
                                     {"query": "x", "top_k": 1000}, {}])
def test_invalid_requests_rejected(client, payload):
    assert client.post("/search", json=payload).status_code == 422


def test_missing_artifacts_gives_503(tmp_path):
    c = TestClient(create_app(tmp_path, "int8"))
    assert c.get("/health").status_code == 503


def test_fp32_and_int8_rankings_largely_agree(artifacts):
    q = "why does scheduler get hangs on windows"
    a = [h.doc_id for h in SearchEngine(artifacts, "fp32").search(q, 10, 0)["results"]]
    b = [h.doc_id for h in SearchEngine(artifacts, "int8").search(q, 10, 0)["results"]]
    assert len(set(a) & set(b)) >= 6


def _copy(artifacts, tmp_path):
    return Path(shutil.copytree(artifacts, tmp_path / "bundle"))


def test_matching_index_is_reused(artifacts, tmp_path, monkeypatch):
    art = _copy(artifacts, tmp_path)
    eng = SearchEngine(art, "fp32")
    eng.save_index()
    monkeypatch.setattr(SearchEngine, "encode", lambda *a, **k: pytest.fail("index was rebuilt"))
    assert np.array_equal(SearchEngine(art, "fp32").doc_emb, eng.doc_emb)


def test_index_without_fingerprint_is_rebuilt(artifacts, tmp_path):
    """Regression: an old corpus_emb_*.npy from a previous run must not be served."""
    art = _copy(artifacts, tmp_path)
    fresh = SearchEngine(art, "fp32").doc_emb
    np.save(art / "corpus_emb_fp32.npy", np.zeros_like(fresh))
    assert np.allclose(SearchEngine(art, "fp32").doc_emb, fresh, atol=1e-6)


def test_index_is_rebuilt_when_a_document_changes(artifacts, tmp_path):
    """Same document count, different text: the old embeddings must not be served."""
    art = _copy(artifacts, tmp_path)
    old = SearchEngine(art, "fp32")
    old.save_index()
    path = art / "corpus.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["text"] = "payments crashes on windows"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    new = SearchEngine(art, "fp32")
    assert not np.allclose(new.doc_emb[0], old.doc_emb[0], atol=1e-3)


def test_concurrent_first_requests_load_the_engine_once(artifacts, monkeypatch):
    loads = []
    init = SearchEngine.__init__

    def slow_init(self, *a, **k):
        loads.append(1)
        time.sleep(0.2)
        init(self, *a, **k)

    monkeypatch.setattr(SearchEngine, "__init__", slow_init)
    c = TestClient(create_app(artifacts, "int8"))
    with ThreadPoolExecutor(4) as pool:
        codes = list(pool.map(lambda _: c.get("/health").status_code, range(4)))
    assert codes == [200] * 4 and len(loads) == 1
