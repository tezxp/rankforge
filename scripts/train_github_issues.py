#!/usr/bin/env python
"""Train on Firefox duplicate bug reports, test on real VS Code GitHub issues.

Data: GitBugs (Patil 2025, arXiv:2504.09651, CC BY 4.0), downloaded from HuggingFace. No VS Code
issue is used for training or tuning. Each VS Code issue with a known duplicate is a query (title +
body); the system must find its duplicates among all other VS Code issues.

    python scripts/train_github_issues.py --output-dir artifacts_issues
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from rankforge.api import SearchEngine  # noqa: E402
from rankforge.bi_encoder import BiEncoder, encode, train_bi_encoder  # noqa: E402
from rankforge.common import get_device, load_config, load_tokenizer, save_json, set_seed  # noqa: E402
from rankforge.cross_encoder import build_cross_encoder, score_pairs, train_cross_encoder_listwise  # noqa: E402
from rankforge.data import ContrastiveDataset, Corpus, Query, bm25_tokenize, make_contrastive_collate  # noqa: E402
from rankforge.evaluate import evaluate_rankings, format_table, rerank, tune_blend_weight  # noqa: E402
from rankforge.export_onnx import export_all  # noqa: E402

REPO = "av9ash/GitBugs"
LENGTHS = {"max_query_len": 128, "max_doc_len": 256, "max_pair_len": 320}


# --------------------------------------------------------------------------- data
def clean(title: str, body: str) -> str:
    """Title + body without HTML comments, links or issue numbers (which could reveal the answer)."""
    text = f"{title}\n{body[:6000]}"
    text = re.sub(r"<!--.*?-->|!?\[[^\]]*\]\([^)]*\)|https?://\S+|#\d+", " ", text, flags=re.S)
    return re.sub(r"\s+", " ", text).strip()[:2000]


def read_csv(path: str) -> list[dict]:
    csv.field_size_limit(10**9)
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX"))
            text = z.read(name).decode("utf-8", "replace")
    else:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    return list(csv.DictReader(io.StringIO(text, newline="")))


def load_project(issues_file: str, pairs_file: str, prefix: str, seed: int
                 ) -> tuple[Corpus, list[Query], dict[str, str]]:
    """All issues as the corpus, every issue with a known duplicate as a query, and issue titles."""
    from huggingface_hub import hf_hub_download

    get = lambda f: hf_hub_download(REPO, f, repo_type="dataset")  # noqa: E731
    rows = read_csv(get(issues_file))
    issues = {r["Issue id"].strip(): clean(r["Summary"] or "", r["Description"] or "") for r in rows}
    titles = {prefix + r["Issue id"].strip(): clean(r["Summary"] or "", "") for r in rows}
    ids = [i for i, t in issues.items() if t]
    known, parent = set(ids), {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in read_csv(get(pairs_file)):
        a = row["Issue id"].strip()
        for b in (row.get("Duplicates") or row.get("Duplicate id") or "").split(","):
            if a in known and b.strip() in known and a != b.strip():
                parent[find(a)] = find(b.strip())
    number = {i: n for n, i in enumerate(ids)}
    groups = [number[find(i)] if i in parent else number[i] for i in ids]
    members: dict[int, list[str]] = {}
    for i, g in zip(ids, groups):
        members.setdefault(g, []).append(prefix + i)
    corpus = Corpus([prefix + i for i in ids], [issues[i] for i in ids], groups)
    rng, queries = random.Random(seed), []
    for did, text, g in zip(corpus.doc_ids, corpus.texts, groups):
        others = [m for m in members[g] if m != did]
        if others:  # qid is the issue's own doc_id, so that it can be excluded from its results
            queries.append(Query(did, text, g, rng.choice(others), set(others)))
    return corpus, queries, titles


def shrink(corpus: Corpus, queries: list[Query], n_queries: int, n_docs: int) -> tuple[Corpus, list[Query]]:
    """Small consistent subset, for smoke tests."""
    queries = queries[:n_queries]
    keep = {q.qid for q in queries}.union(*(q.relevant for q in queries))
    keep |= set(corpus.doc_ids[:n_docs])
    idx = [i for i, d in enumerate(corpus.doc_ids) if d in keep]
    return Corpus([corpus.doc_ids[i] for i in idx], [corpus.texts[i] for i in idx],
                  [corpus.groups[i] for i in idx]), queries


# --------------------------------------------------------------------------- retrieval
def top_without_self(scores: np.ndarray, corpus: Corpus, query: Query, k: int) -> list[str]:
    scores = scores.copy()
    scores[corpus.index[query.qid]] = -np.inf
    k = min(k, len(scores) - 1)
    top = np.argpartition(-scores, k - 1)[:k]
    return [corpus.doc_ids[i] for i in top[np.argsort(-scores[top], kind="stable")]]


class SparseBM25:
    """BM25 (k1=1.5, b=0.75) as a sparse matrix; long queries over 30k documents stay fast."""

    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        self.vec = CountVectorizer(tokenizer=bm25_tokenize, lowercase=False, token_pattern=None)
        tf = self.vec.fit_transform(corpus.texts).astype(np.float32).tocoo()
        n, length = tf.shape[0], np.asarray(tf.tocsr().sum(1)).ravel()
        df = np.bincount(tf.col, minlength=tf.shape[1])
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        weight = idf[tf.col] * tf.data * 2.5 / (tf.data + 1.5 * (0.25 + 0.75 * length[tf.row] / length.mean()))
        self.w = sp.csr_matrix((weight, (tf.row, tf.col)), shape=tf.shape).T.tocsr()

    def rank(self, queries: list[Query], k: int) -> dict[str, list[str]]:
        q = self.vec.transform([x.text for x in queries])
        return {x.qid: top_without_self(np.asarray((q[i] @ self.w).todense()).ravel(), self.corpus, x, k)
                for i, x in enumerate(queries)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--output-dir", default="artifacts_issues")
    ap.add_argument("--device", default=None)
    ap.add_argument("--rerank-epochs", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="tiny subset, to check that everything runs")
    args = ap.parse_args()
    t0, cfg, device, out = time.time(), load_config(args.config), get_device(args.device), Path(args.output_dir)
    cfg["model"].update(LENGTHS)
    cfg["cross_encoder"]["epochs"] = args.rerank_epochs
    seed, k = cfg["seed"], cfg["eval"]["rerank_k"]
    out.mkdir(parents=True, exist_ok=True)

    fx, fx_q, _ = load_project("firefox/Firefox_bugs.csv", "firefox/Firefox_bugs-combined.csv", "firefox#", seed)
    vs, vs_q, vs_titles = load_project("ms_vscode_bugs/vscode_bugs.csv.zip", "ms_vscode_bugs/vscode_bugs-combined.csv",
                            "vscode#", seed)
    if args.smoke:
        fx, fx_q = shrink(fx, fx_q, 200, 600)
        vs, vs_q = shrink(vs, vs_q, 40, 400)
    groups = sorted({q.group for q in fx_q})
    random.Random(seed).shuffle(groups)
    val_groups = set(groups[:max(1, len(groups) // 10)])
    train_q = [q for q in fx_q if q.group not in val_groups]
    val_q = [q for q in fx_q if q.group in val_groups]
    print(f"Firefox: {len(fx)} reports, {len(train_q)} train / {len(val_q)} validation queries\n"
          f"VS Code: {len(vs)} issues, {len(vs_q)} test queries in {len({q.group for q in vs_q})} duplicate groups")

    names = cfg["model"]
    tok, ctok = load_tokenizer(names["backbone"]), load_tokenizer(names["cross_backbone"])

    def dense(model, corpus, queries, depth=100):
        d_emb = encode(model, tok, corpus.texts, LENGTHS["max_doc_len"], device)
        q_emb = encode(model, tok, [q.text for q in queries], LENGTHS["max_query_len"], device)
        ranked, sims = {}, {}
        for q, e in zip(queries, q_emb):
            s = d_emb @ e
            ranked[q.qid] = top_without_self(s, corpus, q, depth)
            sims[q.qid] = {d: float(s[corpus.index[d]]) for d in ranked[q.qid][:k]}
        return ranked, sims

    # Issue bodies hold a lot of template text, so BM25 also gets a title-only query.
    bm25, results = SparseBM25(vs), {}
    title_q = [Query(q.qid, vs_titles[q.qid], q.group, q.positive, q.relevant) for q in vs_q]
    results["BM25 (title + body query)"] = evaluate_rankings(bm25.rank(vs_q, 10), vs_q)
    results["BM25 (title-only query)"] = evaluate_rankings(bm25.rank(title_q, 10), vs_q)
    set_seed(seed)
    bi = BiEncoder.build(names["backbone"], tok, 256, seed)
    results["Zero-shot Bi-Encoder"] = evaluate_rankings(dense(bi, vs, vs_q)[0], vs_q)
    print(format_table(results), flush=True)

    # Hard negatives: BM25 candidates outside the query's duplicate group.
    n_neg = cfg["data"]["hard_negatives_per_query"]
    mined = SparseBM25(fx).rank(train_q, cfg["data"]["bm25_mining_depth"])
    hard = {q.qid: [d for d in mined[q.qid] if d not in q.relevant][:n_neg] for q in train_q}
    loader = DataLoader(ContrastiveDataset(train_q, fx, hard), batch_size=cfg["bi_encoder"]["batch_size"],
                        shuffle=True, drop_last=True,
                        collate_fn=make_contrastive_collate(tok, LENGTHS["max_query_len"], LENGTHS["max_doc_len"]))
    info = {"bi_encoder": train_bi_encoder(bi, loader, cfg, device)}
    train_rank, _ = dense(bi, fx, train_q)
    val_rank, val_sims = dense(bi, fx, val_q)

    set_seed(seed)
    cross = build_cross_encoder(names["cross_backbone"], cfg["cross_encoder"]["head"], ctok, 256)
    score = lambda q, docs: score_pairs(cross, ctok, q, docs, LENGTHS["max_pair_len"], device)  # noqa: E731
    # one ranking list per query: use only its canonical positive
    one = [Query(q.qid, q.text, q.group, q.positive, {q.positive}) for q in train_q]
    cands = {q.qid: [d for d in train_rank[q.qid] if d not in q.relevant] for q in train_q}
    info["cross_encoder"] = train_cross_encoder_listwise(cross, ctok, one, fx, cands, cfg, device)
    blend, curve = tune_blend_weight(val_rank, val_sims, val_q, fx, score, k)
    print(f"blend weight={blend}  Firefox validation MRR@10: two-stage={curve[blend]:.4f}, "
          f"bi-encoder={evaluate_rankings(val_rank, val_q)['MRR@10']:.4f}", flush=True)

    ranked, sims = dense(bi, vs, vs_q)
    results["Fine-tuned Bi-Encoder"] = evaluate_rankings(ranked, vs_q)
    final = rerank(ranked, vs_q, vs, score, k, sims, blend)
    results[f"Two-stage, blended (top-{k})"] = evaluate_rankings(final, vs_q)
    print(format_table(results), flush=True)

    # ------------------------------------------------------------------ serving bundle over VS Code issues
    bi.cpu().save(out / "bi_encoder", tok)
    cross.cpu().save(out / "cross_encoder", ctok)
    with open(out / "corpus.jsonl", "w") as f:
        f.writelines(json.dumps({"doc_id": d, "text": t}) + "\n" for d, t in zip(vs.doc_ids, vs.texts))
    save_json({**LENGTHS, "blend_weight": blend}, out / "serving.json")
    report = export_all(bi, cross, tok, ctok, out / "onnx", [q.text for q in vs_q[:16]], vs.texts[:16],
                        max_len=LENGTHS["max_pair_len"])
    eng = SearchEngine(out, "int8")
    eng.save_index()
    for label, depth in (("Bi-Encoder", 0), (f"Two-stage top-{k}", k)):
        served = {q.qid: [h.doc_id for h in eng.search(q.text, 11, depth and depth + 1)["results"]
                          if h.doc_id != q.qid][:10] for q in vs_q}
        results[f"{label}, served ONNX INT8"] = evaluate_rankings(served, vs_q)
    print("\n" + format_table(results))
    first = lambda r, q: next((1 / (i + 1) for i, d in enumerate(r[q.qid][:10]) if d in q.relevant), 0.0)  # noqa: E731
    per_query = [{"qid": q.qid, "group": q.group, "bi": first(ranked, q), "two_stage": first(final, q)} for q in vs_q]
    save_json({"dataset": REPO, "train_queries": len(train_q), "val_queries": len(val_q),
               "test_queries": len(vs_q), "test_corpus": len(vs), "blend_weight": blend,
               "blend_validation_mrr": curve, "results": results, "train": info, "onnx": report,
               "reciprocal_ranks": per_query, "total_seconds": time.time() - t0}, out / "metrics.json")
    (out / "results_table.md").write_text(format_table(results) + "\n")
    print(f"wrote {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
