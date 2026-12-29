import json

import numpy as np
import pytest
import torch

from rankforge.export_onnx import make_session, ort_feed

TOL = 1e-4


@pytest.mark.parametrize("texts", [
    ["login crashes on linux"],                                     # batch 1 (online query path)
    ["db hangs", "the cache module leaks when running on docker . please help", "x"],
])
def test_bi_encoder_fp32_parity(artifacts, tiny_models, tiny_tokenizer, texts):
    bi, _ = tiny_models
    sess = make_session(artifacts / "onnx" / "bi_encoder_fp32.onnx")
    enc = tiny_tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        ref = bi(enc["input_ids"], enc["attention_mask"]).numpy()
    got = sess.run(None, ort_feed(sess, {k: v.numpy() for k, v in enc.items()}))[0]
    assert np.max(np.abs(ref - got)) < TOL
    cos = (ref * got).sum(1)  # both L2-normalised
    assert np.all(cos > 1 - TOL)


def test_cross_encoder_fp32_parity(artifacts, tiny_models, tiny_tokenizer):
    _, cross = tiny_models
    sess = make_session(artifacts / "onnx" / "cross_encoder_fp32.onnx")
    qs = ["login crashes", "db hangs on macos", "why does cache leak"]
    ds = ["login module crashes on linux", "datastore freezes", "the lru bloats on docker . help"]
    enc = tiny_tokenizer(qs, ds, padding=True, truncation="longest_first", max_length=88,
                         return_tensors="pt")
    with torch.no_grad():
        ref = cross(enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]).numpy()
    got = sess.run(None, ort_feed(sess, {k: v.numpy() for k, v in enc.items()}))[0]
    assert got.shape == (3,)
    assert np.max(np.abs(ref - got)) < TOL


def test_export_report_parity_and_int8_quality(artifacts):
    report = json.loads((artifacts / "parity.json").read_text())
    assert report["bi_fp32"]["max_abs_diff"] < TOL
    assert report["cross_fp32"]["max_abs_diff"] < TOL
    # INT8 is approximate, but must stay close in direction
    assert report["bi_int8"]["min_cosine"] > 0.99


def test_int8_models_are_smaller(artifacts):
    d = artifacts / "onnx"
    for name in ("bi_encoder", "cross_encoder"):
        fp32 = (d / f"{name}_fp32.onnx").stat().st_size
        int8 = (d / f"{name}_int8.onnx").stat().st_size
        assert int8 < 0.6 * fp32


def test_dynamic_axes_accept_unseen_shapes(artifacts, tiny_tokenizer):
    sess = make_session(artifacts / "onnx" / "bi_encoder_int8.onnx")
    long_text = " ".join(["login crashes on linux"] * 12)
    enc = tiny_tokenizer([long_text] * 7, padding=True, truncation=True, max_length=60,
                         return_tensors="np")
    out = sess.run(None, ort_feed(sess, enc))[0]
    assert out.shape == (7, 128) and np.isfinite(out).all()
