"""Pretrained-head reranker and listwise training, offline with a tiny random BERT."""
import random

import numpy as np
import pytest
import torch
from transformers import BertForSequenceClassification

from rankforge.common import load_config, tiny_bert_config
from rankforge.cross_encoder import (CrossEncoder, PretrainedCrossEncoder, build_cross_encoder,
                                     build_rerank_lists, load_cross_encoder,
                                     train_cross_encoder_listwise)
from rankforge.data import Corpus, Query
from rankforge.export_onnx import export_cross_encoder, make_session, ort_feed


@pytest.fixture
def pretrained(tiny_tokenizer):
    torch.manual_seed(0)
    cfg = tiny_bert_config(len(tiny_tokenizer))
    cfg.num_labels = 1
    return PretrainedCrossEncoder(BertForSequenceClassification(cfg)).eval()


def test_pretrained_reranker_roundtrip_and_onnx_parity(pretrained, tiny_tokenizer, tmp_path):
    enc = tiny_tokenizer(["login crashes", "db hangs"], ["signin aborts on linux", "cache leaks"],
                         padding=True, return_tensors="pt")
    pretrained.save(tmp_path / "ce", tiny_tokenizer)
    loaded = load_cross_encoder(tmp_path / "ce").eval()
    assert isinstance(loaded, PretrainedCrossEncoder)
    with torch.no_grad():
        ref = pretrained(**enc).numpy()
        assert np.allclose(loaded(**enc).numpy(), ref, atol=1e-6)
    sess = make_session(export_cross_encoder(pretrained, tiny_tokenizer, tmp_path / "ce.onnx"))
    got = sess.run(None, ort_feed(sess, {k: v.numpy() for k, v in enc.items()}))[0]
    assert got.shape == (2,) and np.max(np.abs(got - ref)) < 1e-4


def test_pooled_reranker_still_loads(tiny_models, tiny_tokenizer, tmp_path):
    tiny_models[1].save(tmp_path / "ce", tiny_tokenizer)
    assert isinstance(load_cross_encoder(tmp_path / "ce"), CrossEncoder)


def test_unknown_head_raises(tiny_tokenizer):
    with pytest.raises(ValueError):
        build_cross_encoder("tiny", "nope", tiny_tokenizer, 64)


def test_rerank_lists_put_the_positive_first_and_skip_other_answers():
    corpus = Corpus(["a", "b", "c", "d"], ["ta", "tb", "tc", "td"], [0, 1, 2, 3])
    qs = [Query("q0", "same words", 0, "a", {"a"}), Query("q1", "same words", 1, "b", {"b"})]
    cands = {q.qid: ["b", "a", "c"] for q in qs}
    lists = build_rerank_lists(qs, corpus, cands, 2, 20, random.Random(0))
    assert [docs[0] for _, docs in lists] == ["ta", "tb"]
    assert all(set(docs[1:]) == {"tc", "td"} for _, docs in lists)


def test_listwise_training_reduces_loss(pretrained, synthetic, tiny_tokenizer):
    corpus, _, train, _ = synthetic
    train = train[:32]
    cfg = load_config("configs/default.yaml", tiny_smoke=True)
    cfg["cross_encoder"].update(epochs=6, batch_size=8, lr=1e-3, negatives_per_query=3)
    rng = random.Random(0)
    cands = {q.qid: rng.sample(corpus.doc_ids, 20) for q in train}
    info = train_cross_encoder_listwise(pretrained, tiny_tokenizer, train, corpus, cands, cfg,
                                        torch.device("cpu"), log=lambda *_: None)
    assert info["loss_history"][-1] < info["loss_history"][0]
