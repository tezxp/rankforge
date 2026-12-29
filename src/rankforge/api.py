"""FastAPI service: two-stage search running entirely on ONNX Runtime.

Run:  RANKFORGE_ARTIFACTS=artifacts uvicorn rankforge.api:app --port 8000
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .common import load_json, load_tokenizer, save_json
from .export_onnx import make_session, ort_feed


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(10, ge=1, le=100)
    rerank_k: int = Field(20, ge=0, le=200, description="stage-1 depth to rerank; 0 disables stage 2")


class Hit(BaseModel):
    doc_id: str
    text: str
    bi_score: float
    rerank_score: float | None = None
    score: float | None = Field(None, description="final score: rerank_score + blend_weight * bi_score")


class SearchResponse(BaseModel):
    query: str
    results: list[Hit]
    latency_ms: dict[str, float]


class SearchEngine:
    def __init__(self, artifacts: str | Path, precision: str = "int8", threads: int | None = None):
        art = Path(artifacts)
        if precision not in {"fp32", "int8"}:
            raise ValueError("precision must be fp32 or int8")
        self.precision = precision
        cfg = load_json(art / "serving.json")
        self.max_q, self.max_d, self.max_pair = cfg["max_query_len"], cfg["max_doc_len"], cfg["max_pair_len"]
        self.blend_weight = float(cfg.get("blend_weight", 0.0))
        self.tok_dir = art / "bi_encoder" / "tokenizer"
        self.tok = load_tokenizer(str(self.tok_dir))
        self.ctok = load_tokenizer(str(art / "cross_encoder" / "tokenizer"))
        self.model_path = art / "onnx" / f"bi_encoder_{precision}.onnx"
        self.emb_path = art / f"corpus_emb_{precision}.npy"
        self.emb_meta_path = art / f"corpus_emb_{precision}.meta.json"
        self.bi = make_session(self.model_path, threads)
        # Reranking runs one document per worker on single-threaded sessions: no padding is computed
        # and it scales better than splitting each small operator across threads.
        self.workers = threads or min(8, os.cpu_count() or 1)
        self.cross = make_session(art / "onnx" / f"cross_encoder_{precision}.onnx", 1)
        self.pool = ThreadPoolExecutor(self.workers, thread_name_prefix="rerank")
        rows = [json.loads(l) for l in open(art / "corpus.jsonl")]
        self.doc_ids = [r["doc_id"] for r in rows]
        self.texts = [r["text"] for r in rows]
        self.doc_emb = self._load_or_build_index()

    def _index_fingerprint(self) -> str:
        """Hash of everything the corpus embeddings depend on: model, tokenizer, length, texts."""
        h = hashlib.sha256()
        h.update(self.model_path.read_bytes())
        for path in sorted(p for p in self.tok_dir.iterdir() if p.is_file()):
            h.update(path.read_bytes())  # files, not the live tokenizer: encoding mutates its state
        h.update(json.dumps([self.max_d, self.texts]).encode())
        return h.hexdigest()

    def _load_or_build_index(self) -> np.ndarray:
        """Use the cached corpus embeddings only if they were built from exactly these inputs."""
        if self.emb_path.exists() and self.emb_meta_path.exists():
            if load_json(self.emb_meta_path).get("fingerprint") == self._index_fingerprint():
                return np.load(self.emb_path)
        return self.encode(self.texts, self.max_d)

    def save_index(self) -> None:
        """Cache the corpus embeddings so the next start-up can skip encoding."""
        self.emb_meta_path.unlink(missing_ok=True)  # an interrupted save must not look valid
        np.save(self.emb_path, self.doc_emb)
        save_json({"fingerprint": self._index_fingerprint()}, self.emb_meta_path)

    def encode(self, texts: list[str], max_len: int, batch_size: int = 128) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], padding=True, truncation=True,
                           max_length=max_len, return_tensors="np")
            out.append(self.bi.run(None, ort_feed(self.bi, enc))[0])
        return np.concatenate(out).astype(np.float32)

    def rerank_scores(self, query: str, docs: list[str]) -> np.ndarray:
        # padding=False must be explicit: the tokenizer remembers earlier settings
        enc = self.ctok([query] * len(docs), docs, padding=False, truncation="longest_first",
                        max_length=self.max_pair)

        def score(i: int) -> float:
            one = {k: [v[i]] for k, v in enc.items()}
            return float(self.cross.run(None, ort_feed(self.cross, one))[0].reshape(-1)[0])

        longest_first = sorted(range(len(docs)), key=lambda i: -len(enc["input_ids"][i]))
        out = np.empty(len(docs), dtype=np.float32)
        out[longest_first] = list(self.pool.map(score, longest_first))
        return out

    def search(self, query: str, top_k: int = 10, rerank_k: int = 20) -> dict:
        lat = {}
        t0 = time.perf_counter()
        q = self.encode([query], self.max_q)[0]
        t1 = time.perf_counter()
        sims = self.doc_emb @ q
        depth = min(len(sims), max(top_k, rerank_k))
        cand = np.argpartition(-sims, depth - 1)[:depth]
        cand = cand[np.argsort(-sims[cand], kind="stable")]
        t2 = time.perf_counter()
        lat["stage1_encode_ms"] = (t1 - t0) * 1e3
        lat["stage1_retrieve_ms"] = (t2 - t1) * 1e3

        rerank_scores = final = None
        if rerank_k > 0:
            head = cand[:rerank_k]
            rerank_scores = self.rerank_scores(query, [self.texts[i] for i in head])
            blended = rerank_scores + self.blend_weight * sims[head]
            order = np.argsort(-blended, kind="stable")
            cand = np.concatenate([head[order], cand[rerank_k:]])
            rerank_scores = dict(zip(head.tolist(), rerank_scores.tolist()))
            final = dict(zip(head.tolist(), blended.tolist()))
            lat["stage2_rerank_ms"] = (time.perf_counter() - t2) * 1e3
        lat["total_ms"] = (time.perf_counter() - t0) * 1e3

        hits = [Hit(doc_id=self.doc_ids[i], text=self.texts[i], bi_score=float(sims[i]),
                    rerank_score=None if rerank_scores is None else rerank_scores.get(int(i)),
                    score=None if final is None else final.get(int(i)))
                for i in cand[:top_k]]
        return {"query": query, "results": hits, "latency_ms": {k: round(v, 3) for k, v in lat.items()}}


def create_app(artifacts: str | Path | None = None, precision: str | None = None) -> FastAPI:
    artifacts = artifacts or os.environ.get("RANKFORGE_ARTIFACTS", "artifacts")
    precision = precision or os.environ.get("RANKFORGE_PRECISION", "int8")
    app = FastAPI(title="RankForge", version="0.1.0",
                  description="Two-stage neural retrieval: bi-encoder + cross-encoder on ONNX Runtime")
    state: dict = {}
    load_lock = threading.Lock()  # endpoints run in a thread pool: load the engine only once

    def engine() -> SearchEngine:
        if "engine" not in state:
            with load_lock:
                if "engine" not in state:
                    try:
                        state["engine"] = SearchEngine(artifacts, precision)
                    except FileNotFoundError as e:
                        raise HTTPException(503, f"artifacts not ready: {e}") from e
        return state["engine"]

    @app.get("/health")
    def health() -> dict:
        eng = engine()
        return {"status": "ok", "precision": eng.precision, "documents": len(eng.doc_ids)}

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> dict:
        if not req.query.strip():
            raise HTTPException(422, "query must not be blank")
        return engine().search(req.query, req.top_k, req.rerank_k)

    return app


app = create_app()  # engine loads lazily on first request
