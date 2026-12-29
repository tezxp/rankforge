#!/usr/bin/env python
"""Closed-loop load test for a running RankForge API: N clients, each waiting for its response.

    uvicorn rankforge.api:app --app-dir src --port 8000 &
    python scripts/load_test.py --url http://localhost:8000 --artifacts artifacts --clients 1 4 8
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
from pathlib import Path

import httpx
import numpy as np


def run(url: str, queries: list[str], clients: int, seconds: float, rerank_k: int) -> dict:
    latencies, errors, lock = [], [], threading.Lock()
    stop = time.perf_counter() + seconds

    def client(seed: int) -> None:
        rng = random.Random(seed)
        with httpx.Client(base_url=url, timeout=60) as http:
            while time.perf_counter() < stop:
                t = time.perf_counter()
                try:
                    ok = http.post("/search", json={"query": rng.choice(queries), "top_k": 10,
                                                    "rerank_k": rerank_k}).status_code == 200
                except httpx.HTTPError:
                    ok = False
                with lock:
                    (latencies if ok else errors).append((time.perf_counter() - t) * 1e3)

    start = time.perf_counter()
    threads = [threading.Thread(target=client, args=(i,)) for i in range(clients)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    wall = time.perf_counter() - start
    lat = np.array(latencies or [float("nan")])
    return {"clients": clients, "rerank_k": rerank_k, "requests": len(latencies), "errors": len(errors),
            "qps": len(latencies) / wall, "p50_ms": float(np.percentile(lat, 50)),
            "p95_ms": float(np.percentile(lat, 95))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--artifacts", default="artifacts", help="queries are drawn from this bundle's corpus")
    ap.add_argument("--clients", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--rerank-k", type=int, nargs="+", default=[0, 10, 20])
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()

    texts = [json.loads(line)["text"] for line in open(Path(args.artifacts) / "corpus.jsonl")]
    queries = [t[:120] for t in random.Random(0).sample(texts, min(200, len(texts))) if t[:120].strip()]
    httpx.get(args.url + "/health", timeout=300).raise_for_status()
    print("| rerank_k | Clients | Requests | Errors | Requests/s | p50 (ms) | p95 (ms) |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for k in args.rerank_k:
        run(args.url, queries, 2, 1.0, k)  # warm-up
        for n in args.clients:
            r = run(args.url, queries, n, args.seconds, k)
            print(f"| {k} | {n} | {r['requests']} | {r['errors']} | {r['qps']:.1f} | "
                  f"{r['p50_ms']:.0f} | {r['p95_ms']:.0f} |", flush=True)


if __name__ == "__main__":
    main()
