"""ONNX export, INT8 dynamic quantisation and PyTorch-vs-ONNX numerical parity checks."""
from __future__ import annotations

import argparse
import contextlib
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .bi_encoder import BiEncoder
from .cross_encoder import CrossEncoder, load_cross_encoder

OPSET = 17


class _CrossExport(nn.Module):
    def __init__(self, m: CrossEncoder):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.m(input_ids, attention_mask, token_type_ids)


@contextlib.contextmanager
def _eager_attention(module: nn.Module):
    """Trace plain matmul/softmax attention: the SDPA trace cannot be fused by ONNX Runtime."""
    configs = {id(m.config): m.config for m in module.modules()
               if hasattr(getattr(m, "config", None), "_attn_implementation")}
    old = {k: c._attn_implementation for k, c in configs.items()}
    try:
        for c in configs.values():
            c._attn_implementation = "eager"
        yield
    finally:
        for k, c in configs.items():
            c._attn_implementation = old[k]


def fuse_bert(path: Path, config) -> None:
    """Merge attention / layer-norm / GELU subgraphs into ONNX Runtime's fused operators, in place.

    Only about a quarter of the unfused graph's time is matrix multiplication, so without this the
    many small operators dominate. Skipped for non-BERT backbones."""
    if getattr(config, "model_type", None) != "bert":
        return
    from onnxruntime.transformers import optimizer

    model = optimizer.optimize_model(str(path), model_type="bert", num_heads=config.num_attention_heads,
                                     hidden_size=config.hidden_size)
    model.save_model_to_file(str(path))


def _export(module: nn.Module, args: tuple, names: list[str], out_name: str, path: Path) -> None:
    module.eval().cpu()
    axes = {n: {0: "batch", 1: "seq"} for n in names}
    axes[out_name] = {0: "batch"}
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(), _eager_attention(module):
        warnings.simplefilter("ignore")
        torch.onnx.export(module, args, str(path), input_names=names, output_names=[out_name],
                          dynamic_axes=axes, opset_version=OPSET, do_constant_folding=True,
                          dynamo=False)


def export_bi_encoder(model: BiEncoder, tokenizer, path: Path, max_len: int = 32) -> Path:
    enc = tokenizer(["example query text", "a second, longer example document text"],
                    padding="max_length", max_length=max_len, truncation=True, return_tensors="pt")
    _export(model, (enc["input_ids"], enc["attention_mask"]),
            ["input_ids", "attention_mask"], "embedding", path)
    fuse_bert(path, model.backbone.config)
    return path


def export_cross_encoder(model: CrossEncoder, tokenizer, path: Path, max_len: int = 48) -> Path:
    enc = tokenizer(["example query", "another query"], ["example doc", "another document"],
                    padding="max_length", max_length=max_len, truncation=True, return_tensors="pt")
    _export(_CrossExport(model), (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]),
            ["input_ids", "attention_mask", "token_type_ids"], "logit", path)
    fuse_bert(path, (model.backbone if hasattr(model, "backbone") else model.model).config)
    return path


def quantize_int8(fp32_path: Path, int8_path: Path) -> Path:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    # One scale per output channel: with a single scale per matrix, MiniLM embeddings drift enough
    # (mean cosine 0.94 vs 0.998) to cost about 0.02 MRR@10. Size and speed are the same.
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8, per_channel=True,
                     # shape inference does not cover the fused operators; their tensors are floats
                     extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT})
    return int8_path


def make_session(path: Path, threads: int | None = None):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        opts.intra_op_num_threads = threads
    # Busy-wait worker threads steal cores from tokenisation/numpy between short calls.
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def ort_feed(session, enc: dict) -> dict[str, np.ndarray]:
    names = {i.name for i in session.get_inputs()}
    return {k: np.asarray(v, dtype=np.int64) for k, v in enc.items() if k in names}


def check_parity(model: nn.Module, session, tokenizer, texts, pair_texts=None,
                 max_len: int = 64) -> dict[str, float]:
    """Max |torch - onnx| on outputs, plus min cosine similarity for embedding outputs."""
    model.eval().cpu()
    if pair_texts is None:
        enc = tokenizer(list(texts), padding=True, truncation=True, max_length=max_len,
                        return_tensors="pt")
        with torch.no_grad():
            ref = model(enc["input_ids"], enc["attention_mask"]).numpy()
    else:
        enc = tokenizer(list(texts), list(pair_texts), padding=True, truncation="longest_first",
                        max_length=max_len, return_tensors="pt")
        with torch.no_grad():
            ref = model(enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]).numpy()
    got = session.run(None, ort_feed(session, {k: v.numpy() for k, v in enc.items()}))[0]
    res = {"max_abs_diff": float(np.max(np.abs(ref - got)))}
    if ref.ndim == 2:
        cos = (ref * got).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1))
        res["min_cosine"] = float(cos.min())
    return res


def export_all(bi: BiEncoder, cross: CrossEncoder, tokenizer, cross_tokenizer, out_dir: Path,
               parity_queries, parity_docs, max_len: int = 64) -> dict:
    """Export both models (FP32 + INT8) and run parity checks. Returns a report dict."""
    out_dir = Path(out_dir)
    bi32 = export_bi_encoder(bi, tokenizer, out_dir / "bi_encoder_fp32.onnx")
    cr32 = export_cross_encoder(cross, cross_tokenizer, out_dir / "cross_encoder_fp32.onnx")
    bi8 = quantize_int8(bi32, out_dir / "bi_encoder_int8.onnx")
    cr8 = quantize_int8(cr32, out_dir / "cross_encoder_int8.onnx")
    texts = list(parity_queries) + list(parity_docs)
    pq = list(parity_queries)[: len(parity_docs)]
    pd = list(parity_docs)[: len(pq)]
    report = {
        "bi_fp32": check_parity(bi, make_session(bi32), tokenizer, texts, max_len=max_len),
        "bi_int8": check_parity(bi, make_session(bi8), tokenizer, texts, max_len=max_len),
        "cross_fp32": check_parity(cross, make_session(cr32), cross_tokenizer, pq, pd, max_len),
        "cross_int8": check_parity(cross, make_session(cr8), cross_tokenizer, pq, pd, max_len),
        "sizes_mb": {p.name: round(p.stat().st_size / 2**20, 3) for p in (bi32, bi8, cr32, cr8)},
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Export trained RankForge models to ONNX (+INT8).")
    ap.add_argument("--artifacts", default="artifacts")
    args = ap.parse_args()
    from .common import load_tokenizer
    import json

    art = Path(args.artifacts)
    bi = BiEncoder.load(art / "bi_encoder")
    cross = load_cross_encoder(art / "cross_encoder")
    tok = load_tokenizer(str(art / "bi_encoder" / "tokenizer"))
    ctok = load_tokenizer(str(art / "cross_encoder" / "tokenizer"))
    docs = [json.loads(l)["text"] for l in open(art / "corpus.jsonl")][:16]
    report = export_all(bi, cross, tok, ctok, art / "onnx", docs[:8], docs[8:16])
    print(json.dumps(report, indent=2))

    from .api import SearchEngine  # imported here: api imports this module
    for precision in ("fp32", "int8"):  # the old index belongs to the old model files
        SearchEngine(art, precision).save_index()


if __name__ == "__main__":
    main()
