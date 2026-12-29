#!/usr/bin/env python
"""Continue training a finished HuggingFace-data bundle's reranker on further dataset rows.

The bundle's test queries and corpus stay fixed, so results remain comparable. Rows after the
bundle's own are split into a validation block (tunes the blend weight) and new training pairs;
any document or query text already in the bundle or validation block is excluded from training.
Then both models are re-exported and the served two-stage path is scored on the test queries.

    python scripts/extend_reranker.py --artifacts artifacts_hf --base-rows 5000 --train-rows 10500
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from rankforge.api import SearchEngine  # noqa: E402
from rankforge.bi_encoder import BiEncoder, encode  # noqa: E402
from rankforge.common import get_device, load_config, load_json, load_tokenizer, save_json, set_seed  # noqa: E402
from rankforge.cross_encoder import load_cross_encoder, score_pairs, train_cross_encoder_listwise  # noqa: E402
from rankforge.data import Corpus, load_hf_pairs, split_queries  # noqa: E402
from rankforge.evaluate import (dense_scores, evaluate_rankings, format_table, rank_dense,  # noqa: E402
                                tune_blend_weight)
from rankforge.export_onnx import export_all  # noqa: E402


def subset(corpus: Corpus, queries, drop_docs: set[str], drop_queries: set[str]):
    """Corpus and queries without the given document / query texts."""
    keep = [i for i, t in enumerate(corpus.texts) if t not in drop_docs]
    sub = Corpus([corpus.doc_ids[i] for i in keep], [corpus.texts[i] for i in keep],
                 [corpus.groups[i] for i in keep])
    out = [q for q in queries if q.positive in sub.index and q.text not in drop_queries]
    for q in out:
        q.relevant = {d for d in q.relevant if d in sub.index}
    return sub, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifacts", default="artifacts_hf")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--base-rows", type=int, required=True, help="hf_max_rows the bundle was trained with")
    ap.add_argument("--val-rows", type=int, default=1000)
    ap.add_argument("--train-rows", type=int, default=10500)
    ap.add_argument("--epochs", type=int, default=1, help="0 = only re-tune, re-export and re-evaluate")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    art, cfg, device = Path(args.artifacts), load_config(args.config), get_device(args.device)
    d, m = cfg["data"], cfg["model"]
    load = lambda n: load_hf_pairs(d["hf_dataset"], d["hf_query_field"], d["hf_doc_field"], n)  # noqa: E731
    base, base_q = load(args.base_rows)
    stored = [json.loads(line)["text"] for line in open(art / "corpus.jsonl")]
    if stored != base.texts:
        raise SystemExit("--base-rows does not reproduce this bundle's corpus")
    _, test_q = split_queries(base_q, d["test_fraction"], cfg["seed"])
    test_docs = {base.texts[base.index[x]] for q in test_q for x in q.relevant}
    base_text = {q.text for q in base_q}

    # Validation: unseen queries over a corpus the size of the real one (test documents removed).
    val_c, val_q = subset(*load(args.base_rows + args.val_rows), test_docs, base_text)
    seen = set(base.texts)
    val_q = [q for q in val_q if val_c.texts[val_c.index[q.positive]] not in seen]

    bi, tok = BiEncoder.load(art / "bi_encoder"), load_tokenizer(str(art / "bi_encoder" / "tokenizer"))
    cross, ctok = load_cross_encoder(art / "cross_encoder"), load_tokenizer(str(art / "cross_encoder" / "tokenizer"))
    k = cfg["eval"]["rerank_k"]

    def stage1(corpus, queries):
        d_emb = encode(bi, tok, corpus.texts, m["max_doc_len"], device)
        q_emb = encode(bi, tok, [q.text for q in queries], m["max_query_len"], device)
        ranked = rank_dense(q_emb, d_emb, queries, corpus)
        return ranked, dense_scores(q_emb, d_emb, ranked, queries, corpus, k)

    info = {}
    if args.epochs:
        everything = load(args.base_rows + args.val_rows + args.train_rows)
        new_c, new_q = subset(*everything, set(base.texts) | set(val_c.texts),
                              base_text | {q.text for q in val_q})
        print(f"new train queries={len(new_q)}  val queries={len(val_q)}  test queries={len(test_q)}")
        cfg["cross_encoder"]["epochs"] = args.epochs
        set_seed(cfg["seed"])
        info = train_cross_encoder_listwise(cross, ctok, new_q, new_c, stage1(new_c, new_q)[0], cfg, device)
        info["new_train_queries"] = len(new_q)
        cross.save(art / "cross_encoder", ctok)

    score = lambda q, docs: score_pairs(cross, ctok, q, docs, m["max_pair_len"], device)  # noqa: E731
    blend, curve = tune_blend_weight(*stage1(val_c, val_q), val_q, val_c, score, k)
    print(f"blend weight={blend}  validation MRR@10={curve[blend]:.4f}")

    report = export_all(bi.cpu(), cross.cpu(), tok, ctok, art / "onnx", [q.text for q in test_q[:16]],
                        base.texts[:16], max_len=m["max_pair_len"])
    save_json({**load_json(art / "serving.json"), "blend_weight": blend}, art / "serving.json")
    results, latency = {}, {}
    for prec in ("fp32", "int8"):
        eng = SearchEngine(art, prec)
        eng.save_index()
        for label, depth in (("Bi-Encoder only", 0), ("Two-stage, top-10", 10), (f"Two-stage, top-{k}", k)):
            ranked, ms = {}, []
            for q in test_q:
                res = eng.search(q.text, top_k=10, rerank_k=depth)
                ranked[q.qid] = [h.doc_id for h in res["results"]]
                ms.append(res["latency_ms"]["total_ms"])
            name = f"{label} (ONNX {prec.upper()})"
            results[name] = evaluate_rankings(ranked, test_q)
            latency[name] = {"p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95))}
    print("\n" + format_table(results))
    for name, v in latency.items():
        print(f"{name}: p50 {v['p50_ms']:.1f} ms, p95 {v['p95_ms']:.1f} ms")
    save_json({"args": vars(args), "blend_weight": blend, "blend_validation_mrr": curve, "train": info,
               "onnx": report, "results": results, "latency": latency}, art / "extended_metrics.json")


if __name__ == "__main__":
    main()
