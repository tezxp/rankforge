"""Bi-Encoder with a custom InfoNCE / MultipleNegativesRanking loss.

* Mean pooling + L2 normalisation -> dot product == cosine similarity.
* InfoNCE over in-batch negatives *and* BM25-mined hard negatives, with a learnable (or fixed)
  temperature tau, parameterised as log(1/tau) and clamped for stability.
* Documents from the query's own duplicate group are masked out of the softmax denominator so a
  duplicate can never be treated as a negative.
* torch.amp autocast (CUDA / CPU; MPS runs in full precision) + gradient clipping.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .common import autocast_ctx, build_backbone, load_json, make_grad_scaler, save_json


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)


class InfoNCELoss(nn.Module):
    """L = -log( exp(s(q,d+)/tau) / sum_j exp(s(q,d_j)/tau) ) over all docs in the batch."""

    def __init__(self, temperature: float = 0.05, learnable: bool = True,
                 min_tau: float = 0.01, max_tau: float = 1.0):
        super().__init__()
        init = torch.tensor(math.log(1.0 / temperature))
        self.log_inv_tau = nn.Parameter(init, requires_grad=learnable)
        self.min_scale, self.max_scale = math.log(1 / max_tau), math.log(1 / min_tau)

    @property
    def temperature(self) -> float:
        return float(1.0 / self.log_inv_tau.detach().clamp(self.min_scale, self.max_scale).exp())

    def forward(self, q: torch.Tensor, d: torch.Tensor, q_groups: torch.Tensor | None = None,
                d_groups: torch.Tensor | None = None) -> torch.Tensor:
        """q: [B, H] normalised queries; d: [N, H] normalised docs, where d[i] is q[i]'s positive
        (i < B) and the remaining N-B rows are hard negatives."""
        q, d = q.float(), d.float()
        b = q.size(0)
        scale = self.log_inv_tau.clamp(self.min_scale, self.max_scale).exp()
        logits = scale * (q @ d.T)                                    # [B, N]
        labels = torch.arange(b, device=q.device)
        if q_groups is not None and d_groups is not None:
            same = q_groups[:, None] == d_groups[None, :]               # duplicates of the query
            same[labels, labels] = False                                # ... except its positive
            logits = logits.masked_fill(same, torch.finfo(logits.dtype).min)
        return F.cross_entropy(logits, labels)


class BiEncoder(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return F.normalize(mean_pool(out.last_hidden_state, attention_mask), dim=-1)

    # ----------------------------------------------------------------- persistence
    def save(self, out_dir: str | Path, tokenizer, extra: dict | None = None) -> None:
        out_dir = Path(out_dir)
        self.backbone.save_pretrained(out_dir / "backbone")
        tokenizer.save_pretrained(out_dir / "tokenizer")
        save_json(extra or {}, out_dir / "meta.json")

    @classmethod
    def load(cls, out_dir: str | Path) -> "BiEncoder":
        from transformers import AutoModel

        return cls(AutoModel.from_pretrained(Path(out_dir) / "backbone"))

    @staticmethod
    def build(name: str, tokenizer, max_len: int, seed: int = 0) -> "BiEncoder":
        return BiEncoder(build_backbone(name, tokenizer, max_len, seed))


@torch.no_grad()
def encode(model: BiEncoder, tokenizer, texts: Sequence[str], max_len: int,
           device: torch.device, batch_size: int = 128, amp: bool = False) -> np.ndarray:
    model.eval().to(device)
    chunks = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(list(texts[i:i + batch_size]), padding=True, truncation=True,
                        max_length=max_len, return_tensors="pt").to(device)
        with autocast_ctx(device, amp):
            emb = model(enc["input_ids"], enc["attention_mask"])
        chunks.append(emb.float().cpu().numpy())
    return np.concatenate(chunks) if chunks else np.zeros((0, 0), dtype=np.float32)


def train_bi_encoder(model: BiEncoder, loader: DataLoader, cfg: dict, device: torch.device,
                     log=print) -> dict:
    """Train with InfoNCE (in-batch + hard negatives). Returns loss history and final tau."""
    bcfg = cfg["bi_encoder"]
    model.to(device).train()
    loss_fn = InfoNCELoss(bcfg["temperature"], bcfg["learnable_temperature"]).to(device)
    params = list(model.parameters()) + [p for p in loss_fn.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=bcfg["lr"], weight_decay=0.01)
    total = max(1, bcfg["epochs"] * len(loader))
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))
    use_amp = bool(bcfg.get("amp", True))
    scaler = make_grad_scaler(device, use_amp)

    history, t0 = [], time.time()
    for epoch in range(bcfg["epochs"]):
        running = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with autocast_ctx(device, use_amp):
                q = model(batch["q_input_ids"], batch["q_attention_mask"])
                d = model(batch["d_input_ids"], batch["d_attention_mask"])
            loss = loss_fn(q, d, batch["q_groups"], batch["d_groups"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, bcfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        epoch_loss = running / max(1, len(loader))
        history.append(epoch_loss)
        log(f"  [bi] epoch {epoch + 1}/{bcfg['epochs']} loss={epoch_loss:.4f} "
            f"tau={loss_fn.temperature:.4f} ({time.time() - t0:.1f}s)")
    return {"loss_history": history, "temperature": loss_fn.temperature,
            "train_seconds": time.time() - t0}


def load_bi_meta(out_dir: str | Path) -> dict:
    return load_json(Path(out_dir) / "meta.json")
