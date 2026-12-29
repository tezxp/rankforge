#!/usr/bin/env python
"""End-to-end RankForge pipeline.

data -> BM25 baseline -> zero-shot bi-encoder -> BM25 hard-negative mining -> fine-tune bi-encoder
-> stage-1 candidates -> train cross-encoder -> two-stage eval -> ONNX export + INT8 + parity
-> serving index. Writes everything under <output_dir>/ and prints the comparison table.

    python scripts/train_pipeline.py --tiny-smoke            # offline, ~minutes on CPU
    python scripts/train_pipeline.py                         # MiniLM on the synthetic fixture
    python scripts/train_pipeline.py --data-source hf        # MiniLM + CodeSearchNet
    python scripts/train_pipeline.py --jsonl-path pairs.jsonl  # MiniLM + your own data
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from rankforge.api import SearchEngine  # noqa: E402
from rankforge.bi_encoder import BiEncoder, encode, train_bi_encoder  # noqa: E402
from rankforge.common import TINY, get_device, load_config, load_tokenizer, save_json, set_seed  # noqa: E402
from rankforge.cross_encoder import (build_cross_encoder, build_rerank_pairs, score_pairs,  # noqa: E402
                                     train_cross_encoder, train_cross_encoder_listwise)
from rankforge.data import (BM25Index, ContrastiveDataset, PairDataset, build_tiny_tokenizer,  # noqa: E402
                            load_data, make_contrastive_collate, make_pair_collate, mine_hard_negatives,
                            split_queries)
from rankforge.evaluate import (dense_scores, evaluate_rankings, format_table, rank_bm25,  # noqa: E402
                                rank_dense, rerank, tune_blend_weight)
from rankforge.export_onnx import export_all  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--tiny-smoke", action="store_true", help="offline tiny transformer + synthetic data")
    ap.add_argument("--data-source", choices=["synthetic", "jsonl", "hf"], default=None,
                    help="override data.source from the config")
    ap.add_argument("--jsonl-path", default=None, help="query/positive pairs; implies --data-source jsonl")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--device", default=None, help="force cuda / mps / cpu")
    ap.add_argument("--no-ablation", action="store_true",
                    help="skip the extra in-batch-only bi-encoder used to isolate hard-negative gains")
    args = ap.parse_args()
    if args.jsonl_path and args.data_source not in (None, "jsonl"):
        ap.error("--jsonl-path only works with --data-source jsonl")

    cfg = load_config(args.config, tiny_smoke=args.tiny_smoke)
    if args.jsonl_path:
        cfg["data"].update(source="jsonl", jsonl_path=args.jsonl_path)
    elif args.data_source:
        cfg["data"]["source"] = args.data_source
    out = Path(args.output_dir or cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    device = get_device(args.device)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    mcfg = cfg["model"]
    t_start = time.time()
    print(f"device={device}  tiny_smoke={args.tiny_smoke}  backbone={mcfg['backbone']}")

    # ------------------------------------------------------------------ data
    data = load_data(cfg)
    corpus, train_q, test_q = data.corpus, data.train, data.test
    assert not ({q.text for q in train_q} & {q.text for q in test_q}), "query overlap!"
    assert not ({q.group for q in train_q} & {q.group for q in test_q}), "group overlap!"
    assert not (set().union(*(q.relevant for q in train_q)) & set().union(*(q.relevant for q in test_q))), \
        "relevant-document overlap!"
    # Held out from both training stages; used only to choose the blend weight.
    train_q, val_q = split_queries(train_q, cfg["data"]["val_fraction"], cfg["seed"] + 1)
    print(f"corpus={len(corpus)} docs  train_queries={len(train_q)}  val_queries={len(val_q)}  "
          f"test_queries={len(test_q)}")
    with open(out / "corpus.jsonl", "w") as f:
        for did, text in zip(corpus.doc_ids, corpus.texts):
            f.write(json.dumps({"doc_id": did, "text": text}) + "\n")

    if mcfg["backbone"] == TINY:
        tok = build_tiny_tokenizer(corpus.texts, out / "tiny_tokenizer")
        ctok = tok
    else:
        tok = load_tokenizer(mcfg["backbone"])
        ctok = load_tokenizer(mcfg["cross_backbone"])

    results: dict[str, dict[str, float]] = {}

    # ------------------------------------------------------------------ 1. BM25
    bm25 = BM25Index(corpus)
    results["BM25 (lexical)"] = evaluate_rankings(rank_bm25(bm25, test_q), test_q)
    print("BM25:", results["BM25 (lexical)"])

    # ------------------------------------------------------------------ 2. zero-shot bi-encoder
    max_len = max(mcfg["max_query_len"], mcfg["max_doc_len"], mcfg["max_pair_len"])
    bi = BiEncoder.build(mcfg["backbone"], tok, max_len, seed=cfg["seed"])
    zs_label = ("Zero-shot Bi-Encoder (untrained tiny init)" if mcfg["backbone"] == TINY
                else "Zero-shot Bi-Encoder (pretrained)")

    rk = cfg["eval"]["rerank_k"]

    def dense_eval(model, queries, with_scores=False):
        d_emb = encode(model, tok, corpus.texts, mcfg["max_doc_len"], device)
        q_emb = encode(model, tok, [q.text for q in queries], mcfg["max_query_len"], device)
        ranked = rank_dense(q_emb, d_emb, queries, corpus)
        return (ranked, dense_scores(q_emb, d_emb, ranked, queries, corpus, rk)) if with_scores else ranked

    results[zs_label] = evaluate_rankings(dense_eval(bi, test_q), test_q)
    print("zero-shot:", results[zs_label])

    # ------------------------------------------------------------------ 3. hard negatives + fine-tune
    t = time.time()
    hard = mine_hard_negatives(bm25, train_q, cfg["data"]["hard_negatives_per_query"],
                               cfg["data"]["bm25_mining_depth"], cfg["seed"])
    mining_s = time.time() - t
    print(f"mined {cfg['data']['hard_negatives_per_query']} BM25 hard negatives/query in {mining_s:.1f}s")
    collate = make_contrastive_collate(tok, mcfg["max_query_len"], mcfg["max_doc_len"])
    bcfg = cfg["bi_encoder"]
    drop_last = len(train_q) >= bcfg["batch_size"]  # otherwise a small dataset would yield no batches

    train_info = {}
    if not args.no_ablation:
        set_seed(cfg["seed"])
        bi_plain = BiEncoder.build(mcfg["backbone"], tok, max_len, seed=cfg["seed"])
        loader = DataLoader(ContrastiveDataset(train_q, corpus, None), batch_size=bcfg["batch_size"],
                            shuffle=True, collate_fn=collate, drop_last=drop_last)
        print("training bi-encoder (ablation: in-batch negatives only)")
        train_info["bi_in_batch_only"] = train_bi_encoder(bi_plain, loader, cfg, device)
        results["Fine-tuned Bi-Encoder (in-batch only)"] = evaluate_rankings(dense_eval(bi_plain, test_q), test_q)
        del bi_plain

    set_seed(cfg["seed"])
    loader = DataLoader(ContrastiveDataset(train_q, corpus, hard), batch_size=bcfg["batch_size"],
                        shuffle=True, collate_fn=collate, drop_last=drop_last)
    print("training bi-encoder (in-batch + BM25 hard negatives)")
    train_info["bi_encoder"] = train_bi_encoder(bi, loader, cfg, device)
    test_stage1, test_sims = dense_eval(bi, test_q, with_scores=True)
    results["Fine-tuned Bi-Encoder (+hard negatives)"] = evaluate_rankings(test_stage1, test_q)
    print("fine-tuned:", results["Fine-tuned Bi-Encoder (+hard negatives)"])

    # ------------------------------------------------------------------ 4. cross-encoder reranker
    ccfg = cfg["cross_encoder"]
    k = ccfg["candidates_k"]
    train_stage1 = dense_eval(bi, train_q)
    set_seed(cfg["seed"])
    cross = build_cross_encoder(mcfg["cross_backbone"], ccfg["head"], ctok, max_len, seed=cfg["seed"] + 1)
    if ccfg.get("init_from_bi_encoder") and ccfg["head"] == "pooled" and mcfg["cross_backbone"] == mcfg["backbone"]:
        # Tiny mode has no pretrained checkpoint: warm-start from the fine-tuned bi-encoder so the
        # reranker begins with useful token representations rather than a random transformer.
        cross.warm_start_from(bi.backbone)
        print("cross-encoder backbone initialised from fine-tuned bi-encoder")
    if ccfg["loss"] == "listwise":
        train_info["cross_encoder"] = train_cross_encoder_listwise(
            cross, ctok, train_q, corpus, train_stage1, cfg, device)
    elif ccfg["loss"] == "bce":
        pairs = build_rerank_pairs(train_q, corpus, train_stage1, ccfg["negatives_per_query"], cfg["seed"])
        n_pos = sum(1 for p in pairs if p[2] == 1.0)
        pos_weight = (len(pairs) - n_pos) / max(1, n_pos)
        print(f"cross-encoder pairs={len(pairs)} (pos={n_pos}, pos_weight={pos_weight:.2f})")
        ploader = DataLoader(PairDataset(pairs), batch_size=ccfg["batch_size"], shuffle=True,
                             collate_fn=make_pair_collate(ctok, mcfg["max_pair_len"]))
        train_info["cross_encoder"] = train_cross_encoder(cross, ploader, cfg, device, pos_weight)
    else:
        raise ValueError(f"unknown cross_encoder.loss {ccfg['loss']!r}")

    score_fn = lambda q, docs: score_pairs(cross, ctok, q, docs, mcfg["max_pair_len"], device)  # noqa: E731
    val_stage1, val_sims = dense_eval(bi, val_q, with_scores=True)
    blend, blend_curve = tune_blend_weight(val_stage1, val_sims, val_q, corpus, score_fn, rk)
    print(f"blend weight={blend} (validation MRR@10={blend_curve[blend]:.4f}, "
          f"reranker alone={blend_curve[0.0]:.4f})")
    test_scores = {q.qid: score_fn(q.text, [corpus.texts[corpus.index[d]] for d in test_stage1[q.qid][:rk]])
                   for q in test_q}
    by_text = {q.text: test_scores[q.qid] for q in test_q}  # same query text -> same candidates
    cached = lambda text, docs: by_text[text]  # noqa: E731
    results[f"Two-stage: Cross-Encoder order only (top-{rk})"] = evaluate_rankings(
        rerank(test_stage1, test_q, corpus, cached, rk), test_q)
    results[f"Two-stage: Cross-Encoder + Bi-Encoder blend (top-{rk})"] = evaluate_rankings(
        rerank(test_stage1, test_q, corpus, cached, rk, test_sims, blend), test_q)

    # ------------------------------------------------------------------ 5. save, export, index
    bi.cpu(); cross.cpu()
    bi.save(out / "bi_encoder", tok, {"temperature": train_info["bi_encoder"]["temperature"]})
    cross.save(out / "cross_encoder", ctok)
    report = export_all(bi, cross, tok, ctok, out / "onnx",
                        [q.text for q in test_q[:16]], corpus.texts[:16], max_len=mcfg["max_pair_len"])
    print("ONNX parity:", json.dumps(report))
    save_json({"max_query_len": mcfg["max_query_len"], "max_doc_len": mcfg["max_doc_len"],
               "max_pair_len": mcfg["max_pair_len"], "blend_weight": blend}, out / "serving.json")

    for prec in ("fp32", "int8"):
        eng = SearchEngine(out, prec)  # re-encodes unless a cached index matches exactly
        eng.save_index()
        stage1 = {q.qid: [h.doc_id for h in eng.search(q.text, top_k=10, rerank_k=0)["results"]] for q in test_q}
        results[f"Bi-Encoder only served via ONNX {prec.upper()}"] = evaluate_rankings(stage1, test_q)
        # Quality of the actually-served model (ONNX, full two-stage path)
        served = {}
        for q in test_q:
            res = eng.search(q.text, top_k=10, rerank_k=rk)
            served[q.qid] = [h.doc_id for h in res["results"]]
        results[f"Two-stage served via ONNX {prec.upper()}"] = evaluate_rankings(served, test_q)

    table = format_table(results)
    print("\n" + table)
    summary = {
        "mode": f"tiny-smoke ({cfg['data']['source']} data)" if args.tiny_smoke else cfg["data"]["source"],
        "device": str(device), "backbone": mcfg["backbone"],
        "corpus_docs": len(corpus), "train_queries": len(train_q), "val_queries": len(val_q), "test_queries": len(test_q),
        "blend_weight": blend, "blend_validation_mrr": blend_curve,
        "results": results, "train": train_info, "onnx": report,
        "hard_negative_mining_seconds": mining_s, "total_seconds": time.time() - t_start,
    }
    save_json(summary, out / "metrics.json")
    (out / "results_table.md").write_text(table + "\n")
    print(f"\nwrote {out/'metrics.json'}  (total {summary['total_seconds']:.1f}s)")


if __name__ == "__main__":
    main()
