"""Shared fixtures: a small, fully offline artifact bundle (tiny models + synthetic corpus)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rankforge.bi_encoder import BiEncoder  # noqa: E402
from rankforge.common import save_json  # noqa: E402
from rankforge.cross_encoder import CrossEncoder  # noqa: E402
from rankforge.data import build_tiny_tokenizer, make_synthetic, split_queries  # noqa: E402
from rankforge.export_onnx import export_all  # noqa: E402

MAX_Q, MAX_D, MAX_PAIR = 24, 64, 88


@pytest.fixture(scope="session")
def synthetic():
    corpus, queries = make_synthetic(n_issues=200, docs_per_issue=2, seed=7)
    train, test = split_queries(queries, 0.25, seed=7)
    return corpus, queries, train, test


@pytest.fixture(scope="session")
def tiny_tokenizer(synthetic, tmp_path_factory):
    corpus, *_ = synthetic
    return build_tiny_tokenizer(corpus.texts, tmp_path_factory.mktemp("tok"))


@pytest.fixture(scope="session")
def tiny_models(tiny_tokenizer):
    torch.manual_seed(0)
    bi = BiEncoder.build("tiny", tiny_tokenizer, 128, seed=0).eval()
    cross = CrossEncoder.build("tiny", tiny_tokenizer, 128, seed=1).eval()
    return bi, cross


@pytest.fixture(scope="session")
def artifacts(synthetic, tiny_tokenizer, tiny_models, tmp_path_factory) -> Path:
    """Untrained tiny models exported exactly as the pipeline does — enough to test serving."""
    corpus, queries, *_ = synthetic
    bi, cross = tiny_models
    out = tmp_path_factory.mktemp("artifacts")
    bi.save(out / "bi_encoder", tiny_tokenizer, {"temperature": 0.05})
    cross.save(out / "cross_encoder", tiny_tokenizer)
    with open(out / "corpus.jsonl", "w") as f:
        for did, text in zip(corpus.doc_ids, corpus.texts):
            f.write(json.dumps({"doc_id": did, "text": text}) + "\n")
    save_json({"max_query_len": MAX_Q, "max_doc_len": MAX_D, "max_pair_len": MAX_PAIR},
              out / "serving.json")
    report = export_all(bi, cross, tiny_tokenizer, tiny_tokenizer, out / "onnx",
                        [q.text for q in queries[:8]], corpus.texts[:8], max_len=MAX_PAIR)
    save_json(report, out / "parity.json")
    return out
