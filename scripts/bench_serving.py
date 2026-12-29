#!/usr/bin/env python
"""Serving benchmark: PyTorch FP32 vs ONNX Runtime FP32 vs ONNX Runtime INT8.

Measures, on the same inputs and thread count:
  * bi-encoder query encoding (batch=1, the online path)
  * cross-encoder reranking of `rerank_k` candidates (one batched call per query)
  * full two-stage search (encode + retrieve + rerank)
and reports p50 / p95 latency (ms) and throughput (queries/s).

    python scripts/bench_serving.py --artifacts artifacts --iters 200
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rankforge.api import SearchEngine  # noqa: E402
from rankforge.bi_encoder import BiEncoder  # noqa: E402
from rankforge.common import load_json, load_tokenizer  # noqa: E402
from rankforge.cross_encoder import load_cross_encoder  # noqa: E402


def timeit(fn, queries, iters: int, warmup: int = 10) -> dict:
    for i in range(warmup):
        fn(queries[i % len(queries)])
    lat = []
    t0 = time.perf_counter()
    for i in range(iters):
        s = time.perf_counter()
        fn(queries[i % len(queries)])
        lat.append((time.perf_counter() - s) * 1e3)
    wall = time.perf_counter() - t0
    lat = np.asarray(lat)
    return {"p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
            "mean_ms": float(lat.mean()), "qps": iters / wall}


class TorchEngine:
    """PyTorch FP32 equivalent of SearchEngine, for an apples-to-apples comparison."""

    def __init__(self, art: Path, doc_emb: np.ndarray, texts: list[str]):
        cfg = load_json(art / "serving.json")
        self.max_q, self.max_pair = cfg["max_query_len"], cfg["max_pair_len"]
        self.tok = load_tokenizer(str(art / "bi_encoder" / "tokenizer"))
        self.ctok = load_tokenizer(str(art / "cross_encoder" / "tokenizer"))
        self.bi = BiEncoder.load(art / "bi_encoder").eval()
        self.cross = load_cross_encoder(art / "cross_encoder").eval()
        self.doc_emb, self.texts = doc_emb, texts

    @torch.inference_mode()
    def encode(self, q: str) -> np.ndarray:
        e = self.tok([q], padding=True, truncation=True, max_length=self.max_q, return_tensors="pt")
        return self.bi(e["input_ids"], e["attention_mask"])[0].numpy()

    @torch.inference_mode()
    def rerank(self, q: str, docs: list[str]) -> np.ndarray:
        e = self.ctok([q] * len(docs), docs, padding=True, truncation="longest_first",
                      max_length=self.max_pair, return_tensors="pt")
        return self.cross(**e).numpy()



def two_stage(q: str, encode_fn, rerank_fn, doc_emb: np.ndarray, texts: list[str], k: int) -> list[int]:
    """Identical retrieve + rerank logic for every backend; only the model calls differ."""
    sims = doc_emb @ encode_fn(q)
    cand = np.argpartition(-sims, k - 1)[:k]
    scores = rerank_fn(q, [texts[i] for i in cand])
    return cand[np.argsort(-scores)].tolist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--rerank-k", type=int, default=20)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    art = Path(args.artifacts)
    torch.set_num_threads(args.threads)
    rows = [json.loads(l) for l in open(art / "corpus.jsonl")]
    texts = [r["text"] for r in rows]
    rng = np.random.default_rng(0)
    # Short query-like strings drawn from the corpus (first clause of a document)
    queries = [texts[i].split(" . ")[0][:120] for i in rng.choice(len(texts), 64, replace=False)]
    docs_for = lambda q: [texts[(hash(q) + j) % len(texts)] for j in range(args.rerank_k)]  # noqa: E731

    engines = {"PyTorch FP32": None, "ONNX FP32": SearchEngine(art, "fp32", args.threads),
               "ONNX INT8": SearchEngine(art, "int8", args.threads)}
    engines["PyTorch FP32"] = TorchEngine(art, engines["ONNX FP32"].doc_emb, texts)

    results: dict[str, dict] = {}
    for name, eng in engines.items():
        if isinstance(eng, TorchEngine):
            enc_fn, rr_fn = eng.encode, eng.rerank
        else:
            enc_fn = lambda q, e=eng: e.encode([q], e.max_q)[0]  # noqa: E731
            rr_fn = eng.rerank_scores
        doc_emb = engines["ONNX FP32"].doc_emb
        full = lambda q, a=enc_fn, b=rr_fn: two_stage(q, a, b, doc_emb, texts, args.rerank_k)  # noqa: E731
        results[name] = {
            "query_encode": timeit(enc_fn, queries, args.iters),
            f"rerank_top{args.rerank_k}": timeit(lambda q, b=rr_fn: b(q, docs_for(q)), queries, args.iters),
            "end_to_end_search": timeit(full, queries, args.iters),
        }
        print(f"done: {name}")

    sizes = {p.name: round(p.stat().st_size / 2**20, 3) for p in sorted((art / "onnx").glob("*.onnx"))}
    base = results["PyTorch FP32"]
    lines = [f"threads={args.threads} iters={args.iters} corpus={len(texts)} rerank_k={args.rerank_k}", "",
             "| Stage | Backend | p50 (ms) | p95 (ms) | Throughput (q/s) | p50 speedup vs PyTorch |",
             "|---|---|---:|---:|---:|---:|"]
    for stage in base:
        for name, r in results.items():
            m = r[stage]
            lines.append(f"| {stage} | {name} | {m['p50_ms']:.3f} | {m['p95_ms']:.3f} | {m['qps']:.1f} | "
                         f"{base[stage]['p50_ms'] / m['p50_ms']:.2f}x |")
    table = "\n".join(lines)
    print("\n" + table)
    print("\nONNX model sizes (MB):", sizes)
    out = {"config": vars(args), "results": results, "onnx_sizes_mb": sizes}
    (art / "bench_serving.json").write_text(json.dumps(out, indent=2))
    (art / "bench_table.md").write_text(table + "\n")


if __name__ == "__main__":
    main()
