import math

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from rankforge.bi_encoder import BiEncoder, InfoNCELoss, mean_pool, train_bi_encoder
from rankforge.common import autocast_ctx, get_device, load_config
from rankforge.cross_encoder import CrossEncoder, build_rerank_pairs
from rankforge.data import (BM25Index, ContrastiveDataset, bm25_tokenize, make_contrastive_collate,
                            make_pair_collate, mine_hard_negatives, split_queries)


# ----------------------------------------------------------------------------- InfoNCE
def test_infonce_matches_manual_computation():
    torch.manual_seed(0)
    q = F.normalize(torch.randn(4, 8), dim=-1)
    d = F.normalize(torch.randn(10, 8), dim=-1)  # 4 positives + 6 hard negatives
    loss = InfoNCELoss(temperature=0.1, learnable=False)(q, d)
    logits = q @ d.T / 0.1
    manual = -torch.log_softmax(logits, dim=1)[torch.arange(4), torch.arange(4)].mean()
    assert torch.allclose(loss, manual, atol=1e-5)


def test_infonce_rewards_alignment():
    torch.manual_seed(0)
    q = F.normalize(torch.randn(8, 16), dim=-1)
    aligned = InfoNCELoss(0.05, learnable=False)(q, q.clone())
    shuffled = InfoNCELoss(0.05, learnable=False)(q, q[torch.randperm(8)])
    assert aligned < shuffled
    assert aligned < 0.1


def test_temperature_learnable_vs_fixed():
    q = F.normalize(torch.randn(4, 8), dim=-1)
    d = F.normalize(torch.randn(4, 8), dim=-1)
    learn = InfoNCELoss(0.05, learnable=True)
    learn(q, d).backward()
    assert learn.log_inv_tau.grad is not None and learn.log_inv_tau.grad.abs() > 0
    assert math.isclose(learn.temperature, 0.05, rel_tol=1e-5)
    fixed = InfoNCELoss(0.05, learnable=False)
    assert not fixed.log_inv_tau.requires_grad


def test_duplicate_documents_are_masked_out_of_the_denominator():
    torch.manual_seed(1)
    q = F.normalize(torch.randn(3, 8), dim=-1)
    d = F.normalize(torch.randn(5, 8), dim=-1)
    q_groups = torch.tensor([0, 1, 2])
    d_groups = torch.tensor([0, 1, 2, 0, 9])  # doc 3 duplicates query 0's issue
    masked = InfoNCELoss(0.1, learnable=False)(q, d, q_groups, d_groups)
    # Reference: for query 0 drop column 3 entirely; other queries keep all columns.
    logits = q @ d.T / 0.1
    terms = []
    for i in range(3):
        cols = [j for j in range(5) if not (i == 0 and j == 3)]
        terms.append(-torch.log_softmax(logits[i, cols], 0)[cols.index(i)])
    assert torch.allclose(masked, torch.stack(terms).mean(), atol=1e-5)


def test_mean_pool_ignores_padding():
    h = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert torch.allclose(mean_pool(h, mask), torch.tensor([[2.0, 2.0]]))


# ----------------------------------------------------------------------------- data
def test_split_has_zero_query_overlap(synthetic):
    _, queries, train, test = synthetic
    assert train and test
    assert not {q.group for q in train} & {q.group for q in test}
    assert not {q.text for q in train} & {q.text for q in test}
    t2, s2 = split_queries(queries, 0.25, seed=7)
    assert [q.qid for q in s2] == [q.qid for q in test]  # deterministic


def test_every_query_has_all_duplicates_as_relevant(synthetic):
    corpus, queries, *_ = synthetic
    for q in queries[:50]:
        assert q.positive in q.relevant and len(q.relevant) == 2
        assert all(corpus.groups[corpus.index[d]] == q.group for d in q.relevant)


def test_bm25_hard_negatives_are_lexical_non_duplicates(synthetic):
    corpus, _, train, _ = synthetic
    bm25 = BM25Index(corpus)
    negs = mine_hard_negatives(bm25, train, n_neg=3, depth=30)
    lexical = 0
    for q in train:
        assert len(negs[q.qid]) == 3 and len(set(negs[q.qid])) == 3
        for did in negs[q.qid]:
            assert corpus.groups[corpus.index[did]] != q.group  # never a duplicate
            q_terms = set(bm25_tokenize(q.text))
            lexical += bool(q_terms & set(bm25_tokenize(corpus.texts[corpus.index[did]])))
    assert lexical / (3 * len(train)) > 0.9  # they really are keyword-overlapping


def test_tiny_tokenizer_has_real_vocab(tiny_tokenizer):
    """Regression: transformers 5 silently ignored BertTokenizerFast(vocab_file=...)."""
    assert len(tiny_tokenizer) > 100
    toks = tiny_tokenizer.tokenize("Login crashes on LINUX")
    assert toks == ["login", "crashes", "on", "linux"]
    pair = tiny_tokenizer("login crashes", "on linux")
    assert pair["token_type_ids"] == [0, 0, 0, 0, 1, 1, 1]


def test_contrastive_collate_shapes(synthetic, tiny_tokenizer):
    corpus, _, train, _ = synthetic
    negs = mine_hard_negatives(BM25Index(corpus), train, 2, 20)
    loader = DataLoader(ContrastiveDataset(train, corpus, negs), batch_size=4,
                        collate_fn=make_contrastive_collate(tiny_tokenizer, 24, 64))
    b = next(iter(loader))
    assert b["q_input_ids"].shape[0] == 4
    assert b["d_input_ids"].shape[0] == 4 + 4 * 2  # positives + hard negatives
    assert b["d_groups"].shape[0] == b["d_input_ids"].shape[0]
    assert torch.equal(b["d_groups"][:4], b["q_groups"])


def test_rerank_pairs_label_duplicates_positive(synthetic):
    corpus, _, train, _ = synthetic
    cands = {q.qid: corpus.doc_ids[:10] for q in train}
    pairs = build_rerank_pairs(train[:5], corpus, cands, n_neg=3)
    pos = [p for p in pairs if p[2] == 1.0]
    assert len(pos) == 10  # 2 duplicates each
    assert len(pairs) - len(pos) <= 15


# ----------------------------------------------------------------------------- training
def test_autocast_context_runs_on_cpu():
    dev = torch.device("cpu")
    with autocast_ctx(dev, True):
        y = torch.nn.Linear(4, 4)(torch.randn(2, 4))
    assert y.dtype == torch.bfloat16
    with autocast_ctx(dev, False):
        assert torch.nn.Linear(4, 4)(torch.randn(2, 4)).dtype == torch.float32
    assert get_device().type in {"cpu", "cuda", "mps"}


def test_bi_encoder_training_reduces_loss(synthetic, tiny_tokenizer):
    corpus, _, train, _ = synthetic
    cfg = load_config("configs/default.yaml", tiny_smoke=True)
    cfg["bi_encoder"].update(epochs=10, batch_size=32)
    torch.manual_seed(0)
    model = BiEncoder.build("tiny", tiny_tokenizer, 128)
    negs = mine_hard_negatives(BM25Index(corpus), train, 1, 20)
    loader = DataLoader(ContrastiveDataset(train, corpus, negs), batch_size=32, shuffle=True,
                        collate_fn=make_contrastive_collate(tiny_tokenizer, 24, 64), drop_last=True)
    info = train_bi_encoder(model, loader, cfg, torch.device("cpu"), log=lambda *_: None)
    assert info["loss_history"][-1] < 0.8 * info["loss_history"][0]


def test_cross_encoder_bce_step_reduces_loss(tiny_tokenizer):
    torch.manual_seed(0)
    model = CrossEncoder.build("tiny", tiny_tokenizer, 128).train()
    pairs = [("login crashes linux", "login crashes on linux", 1.0),
             ("login crashes linux", "db hangs on macos", 0.0)] * 8
    batch = make_pair_collate(tiny_tokenizer, 64)(pairs)
    y = batch.pop("labels")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    first = None
    for _ in range(20):
        loss = loss_fn(model(**batch), y)
        first = first if first is not None else loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.5 * first


def test_cross_encoder_warm_start_copies_backbone(tiny_tokenizer):
    bi = BiEncoder.build("tiny", tiny_tokenizer, 128, seed=3)
    cross = CrossEncoder.build("tiny", tiny_tokenizer, 128, seed=4)
    cross.warm_start_from(bi.backbone)
    w = cross.backbone.embeddings.word_embeddings.weight
    assert torch.equal(w, bi.backbone.embeddings.word_embeddings.weight)
    tte = cross.backbone.embeddings.token_type_embeddings.weight
    assert torch.equal(tte[0], tte[1])


@pytest.mark.parametrize("bad", ["nope"])
def test_unknown_data_source_raises(bad):
    from rankforge.data import load_data
    cfg = load_config("configs/default.yaml", tiny_smoke=True)
    cfg["data"]["source"] = bad
    with pytest.raises(ValueError):
        load_data(cfg)
