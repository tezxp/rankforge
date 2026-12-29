"""The fused, unpadded, parallel rerank path must give the same scores as PyTorch."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnx
import torch

from rankforge.api import SearchEngine
from rankforge.cross_encoder import load_cross_encoder

DOCS = ["db hangs", "login module crashes on linux . please help", "x",
        " ".join(["the cache module leaks when running on docker"] * 6)]


def torch_scores(eng, artifacts, query, docs):
    model = load_cross_encoder(artifacts / "cross_encoder").eval()
    with torch.no_grad():
        return np.array([model(**eng.ctok([query], [d], truncation="longest_first", max_length=eng.max_pair,
                                          return_tensors="pt")).item() for d in docs])


def test_scores_match_pytorch_and_keep_document_order(artifacts):
    eng = SearchEngine(artifacts, "fp32")
    ref = torch_scores(eng, artifacts, "login crashes", DOCS)
    assert np.allclose(eng.rerank_scores("login crashes", DOCS), ref, atol=1e-4)
    assert np.allclose(eng.rerank_scores("login crashes", DOCS[::-1]), ref[::-1], atol=1e-4)


def test_concurrent_searches_do_not_mix_scores(artifacts):
    eng = SearchEngine(artifacts, "fp32")
    queries = ["login crashes", "db hangs on macos", "why does cache leak", "api slow"] * 5
    expected = {q: eng.rerank_scores(q, DOCS) for q in set(queries)}
    with ThreadPoolExecutor(8) as pool:
        for q, got in zip(queries, pool.map(lambda q: eng.rerank_scores(q, DOCS), queries)):
            assert np.allclose(got, expected[q], atol=1e-5)


def test_exported_graphs_have_fused_attention(artifacts):
    for name in ("bi_encoder_fp32", "cross_encoder_fp32"):
        ops = [n.op_type for n in onnx.load(str(artifacts / "onnx" / f"{name}.onnx")).graph.node]
        assert ops.count("Attention") == 2, name  # the tiny model has two layers


def test_export_restores_the_attention_setting(artifacts, tiny_models):
    assert all(m.backbone.config._attn_implementation != "eager" for m in tiny_models)
