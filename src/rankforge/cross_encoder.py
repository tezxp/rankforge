"""Cross-Encoder pair rerankers, trained on stage-1 candidates.

* ``CrossEncoder`` - any encoder plus a new pooled-interaction head (used by tiny mode).
* ``PretrainedCrossEncoder`` - a checkpoint already trained for reranking, scoring head included.

Losses: pointwise BCE, or listwise softmax over one positive and its sampled negatives."""
from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .bi_encoder import mean_pool
from .common import autocast_ctx, build_backbone, load_json, make_grad_scaler, save_json
from .data import Corpus, Query


class CrossEncoder(nn.Module):
    """Joint encoder over ``[CLS] query [SEP] doc [SEP]`` -> relevance logit.

    Every token attends across the query/doc boundary (a true cross-encoder). The head pools the
    query segment (u) and document segment (v) of the *joint* encoding and scores
    ``[u, v, u*v, |u-v|]`` with a small MLP, which gives the reranker a direct interaction signal
    and makes it learn quickly even from a small backbone.
    """

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        hidden = backbone.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(4 * hidden, hidden), nn.GELU(),
                                  nn.Linear(hidden, 1))
        # Skip-path on the joint cosine: the reranker starts from a sensible similarity score and
        # the MLP learns the residual interaction signal on top of it.
        self.cos_scale = nn.Parameter(torch.tensor(10.0))
        self.cos_bias = nn.Parameter(torch.tensor(-8.0))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                token_type_ids: torch.Tensor | None = None) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        h = self.backbone(**kwargs).last_hidden_state
        if token_type_ids is None:  # models without segment ids: pool the whole pair for both
            u = v = mean_pool(h, attention_mask)
        else:
            u = mean_pool(h, attention_mask * (token_type_ids == 0))
            v = mean_pool(h, attention_mask * (token_type_ids == 1))
        u, v = F.normalize(u, dim=-1), F.normalize(v, dim=-1)
        mlp = self.head(torch.cat([u, v, u * v, (u - v).abs()], dim=-1)).squeeze(-1)
        return mlp + self.cos_scale * (u * v).sum(-1) + self.cos_bias

    def warm_start_from(self, backbone: nn.Module) -> None:
        """Copy a (bi-encoder) backbone and give segment B the same type embedding as segment A,
        so document tokens look in-distribution to the transferred weights."""
        self.backbone.load_state_dict(backbone.state_dict(), strict=False)
        emb = getattr(self.backbone, "embeddings", None)
        tte = getattr(emb, "token_type_embeddings", None) if emb is not None else None
        if tte is not None and tte.weight.size(0) > 1:
            with torch.no_grad():
                tte.weight[1:] = tte.weight[0]

    def save(self, out_dir: str | Path, tokenizer) -> None:
        out_dir = Path(out_dir)
        self.backbone.save_pretrained(out_dir / "backbone")
        tokenizer.save_pretrained(out_dir / "tokenizer")
        torch.save({"head": self.head.state_dict(), "cos_scale": self.cos_scale.data,
                    "cos_bias": self.cos_bias.data}, out_dir / "head.pt")
        save_json({"type": "cross_encoder"}, out_dir / "meta.json")

    @classmethod
    def load(cls, out_dir: str | Path) -> "CrossEncoder":
        from transformers import AutoModel

        out_dir = Path(out_dir)
        model = cls(AutoModel.from_pretrained(out_dir / "backbone"))
        state = torch.load(out_dir / "head.pt", map_location="cpu")
        model.head.load_state_dict(state["head"])
        model.cos_scale.data.copy_(state["cos_scale"])
        model.cos_bias.data.copy_(state["cos_bias"])
        return model

    @staticmethod
    def build(name: str, tokenizer, max_len: int, seed: int = 1) -> "CrossEncoder":
        return CrossEncoder(build_backbone(name, tokenizer, max_len, seed))


class PretrainedCrossEncoder(nn.Module):
    """A sequence-classification reranker such as ``cross-encoder/ms-marco-MiniLM-L6-v2``."""

    def __init__(self, model: nn.Module):
        super().__init__()
        if model.config.num_labels != 1:
            raise ValueError("a pretrained reranker must have exactly one output logit")
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                token_type_ids: torch.Tensor | None = None) -> torch.Tensor:
        kwargs = {} if token_type_ids is None else {"token_type_ids": token_type_ids}
        return self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs).logits[:, 0]

    def save(self, out_dir: str | Path, tokenizer) -> None:
        out_dir = Path(out_dir)
        self.model.save_pretrained(out_dir / "model")
        tokenizer.save_pretrained(out_dir / "tokenizer")
        save_json({"type": "pretrained_cross_encoder"}, out_dir / "meta.json")

    @classmethod
    def load(cls, name_or_dir: str | Path) -> "PretrainedCrossEncoder":
        from transformers import AutoModelForSequenceClassification

        return cls(AutoModelForSequenceClassification.from_pretrained(name_or_dir))


def build_cross_encoder(name: str, head: str, tokenizer, max_len: int, seed: int = 1) -> nn.Module:
    if head == "pretrained":
        return PretrainedCrossEncoder.load(name)
    if head == "pooled":
        return CrossEncoder.build(name, tokenizer, max_len, seed)
    raise ValueError(f"unknown cross_encoder.head {head!r}")


def load_cross_encoder(out_dir: str | Path) -> nn.Module:
    """Load whichever reranker type was saved in `out_dir`."""
    if load_json(Path(out_dir) / "meta.json").get("type") == "pretrained_cross_encoder":
        return PretrainedCrossEncoder.load(Path(out_dir) / "model")
    return CrossEncoder.load(out_dir)


def build_rerank_pairs(queries: Sequence[Query], corpus: Corpus,
                       candidates: dict[str, list[str]], n_neg: int,
                       seed: int = 0) -> list[tuple[str, str, float]]:
    """Positives = all duplicates; negatives = the highest stage-1 candidates that aren't duplicates."""
    rng = random.Random(seed)
    pairs = []
    for q in queries:
        for did in q.relevant:
            pairs.append((q.text, corpus.texts[corpus.index[did]], 1.0))
        negs = [d for d in candidates[q.qid] if d not in q.relevant][:n_neg]
        for did in negs:
            pairs.append((q.text, corpus.texts[corpus.index[did]], 0.0))
    rng.shuffle(pairs)
    return pairs


def train_cross_encoder(model: CrossEncoder, loader: DataLoader, cfg: dict, device: torch.device,
                        pos_weight: float = 1.0, log=print) -> dict:
    ccfg = cfg["cross_encoder"]
    model.to(device).train()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=ccfg["lr"], weight_decay=0.01)
    total = max(1, ccfg["epochs"] * len(loader))
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))
    use_amp = bool(ccfg.get("amp", True))
    scaler = make_grad_scaler(device, use_amp)

    history, t0 = [], time.time()
    for epoch in range(ccfg["epochs"]):
        running = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with autocast_ctx(device, use_amp):
                logits = model(**batch)
            loss = loss_fn(logits.float(), labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), ccfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        history.append(running / max(1, len(loader)))
        log(f"  [cross] epoch {epoch + 1}/{ccfg['epochs']} loss={history[-1]:.4f} "
            f"({time.time() - t0:.1f}s)")
    return {"loss_history": history, "train_seconds": time.time() - t0}


def build_rerank_lists(queries: Sequence[Query], corpus: Corpus, candidates: dict[str, list[str]],
                       n_neg: int, depth: int, rng: random.Random) -> list[tuple[str, list[str]]]:
    """One ``(query, [positive, negative, ...])`` list per query and positive.

    Negatives are sampled from the stage-1 top `depth`, skipping documents that are the labelled
    answer to an identically worded query. Queries with too few candidates get random documents."""
    answers: dict[str, set[str]] = {}
    for q in queries:
        answers.setdefault(q.text, set()).update(q.relevant)
    text = lambda d: corpus.texts[corpus.index[d]]  # noqa: E731
    lists = []
    for q in queries:
        skip = answers[q.text]
        pool = [d for d in candidates[q.qid][:depth] if d not in skip]
        if len(pool) < n_neg:
            extra = [d for d in corpus.doc_ids if d not in skip and d not in pool]
            pool += rng.sample(extra, min(len(extra), n_neg - len(pool)))
        for did in sorted(q.relevant):
            negs = rng.sample(pool, min(n_neg, len(pool)))
            lists.append((q.text, [text(did)] + [text(d) for d in negs]))
    return lists


def train_cross_encoder_listwise(model: nn.Module, tokenizer, queries: Sequence[Query], corpus: Corpus,
                                 candidates: dict[str, list[str]], cfg: dict, device: torch.device,
                                 log=print) -> dict:
    """Softmax cross-entropy that ranks each positive above its negatives, resampled every epoch."""
    ccfg, max_len = cfg["cross_encoder"], cfg["model"]["max_pair_len"]
    bs, rng = ccfg["batch_size"], random.Random(cfg["seed"])
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=ccfg["lr"], weight_decay=0.01)
    n_lists = sum(len(q.relevant) for q in queries)
    total = max(1, ccfg["epochs"] * -(-n_lists // bs))
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))
    use_amp = bool(ccfg.get("amp", True))
    scaler = make_grad_scaler(device, use_amp)

    history, t0 = [], time.time()
    for epoch in range(ccfg["epochs"]):
        model.train()
        lists = build_rerank_lists(queries, corpus, candidates, ccfg["negatives_per_query"],
                                   ccfg["candidates_k"], rng)
        rng.shuffle(lists)
        # Group similar lengths to cut padding, then shuffle the batches.
        chunk = bs * 16
        lists = [x for i in range(0, len(lists), chunk)
                 for x in sorted(lists[i:i + chunk], key=lambda x: max(map(len, x[1])))]
        batches = [lists[i:i + bs] for i in range(0, len(lists), bs)]
        rng.shuffle(batches)
        running = 0.0
        for batch in batches:
            enc = tokenizer([q for q, docs in batch for _ in docs], [d for _, docs in batch for d in docs],
                            padding=True, truncation="longest_first", max_length=max_len,
                            return_tensors="pt").to(device)
            with autocast_ctx(device, use_amp):
                logits = model(**enc)
            logits = logits.float().view(len(batch), -1)
            loss = F.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long, device=device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), ccfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        history.append(running / max(1, len(batches)))
        log(f"  [cross/listwise] epoch {epoch + 1}/{ccfg['epochs']} loss={history[-1]:.4f} "
            f"({time.time() - t0:.1f}s)")
    return {"loss_history": history, "train_seconds": time.time() - t0}


@torch.no_grad()
def score_pairs(model: nn.Module, tokenizer, query: str, docs: Sequence[str], max_len: int,
                device: torch.device, batch_size: int = 64) -> np.ndarray:
    model.eval().to(device)
    out = []
    for i in range(0, len(docs), batch_size):
        chunk = list(docs[i:i + batch_size])
        enc = tokenizer([query] * len(chunk), chunk, padding=True, truncation="longest_first",
                        max_length=max_len, return_tensors="pt").to(device)
        out.append(model(**enc).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
