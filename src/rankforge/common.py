"""Shared helpers: config loading, seeding, device/AMP selection, backbone construction."""
from __future__ import annotations

import copy
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

TINY = "tiny"

try:  # keep CLI output readable: silence transformers' per-load weight reports
    from transformers.utils import logging as _hf_logging

    _hf_logging.set_verbosity_error()
    _hf_logging.disable_progress_bar()
except Exception:  # pragma: no cover
    pass


# --------------------------------------------------------------------------- config
def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | os.PathLike, tiny_smoke: bool = False) -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    overrides = cfg.pop("tiny_smoke", {}) or {}
    if tiny_smoke:
        cfg = _deep_merge(cfg, overrides)
    cfg["tiny_smoke"] = tiny_smoke
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- device / AMP
def get_device(prefer: str | None = None) -> torch.device:
    """CUDA > Apple MPS > CPU, unless `prefer` is given."""
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.bfloat16


def autocast_ctx(device: torch.device, enabled: bool):
    """torch.amp.autocast for the active device; a no-op context when disabled.

    MPS always runs in full precision: its autocast is fp16, which needs loss scaling to keep
    small gradients from underflowing, and we only scale on CUDA."""
    if not enabled or device.type == "mps":
        return nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=amp_dtype(device))


def make_grad_scaler(device: torch.device, enabled: bool) -> torch.amp.GradScaler:
    # Loss scaling is only needed for fp16 on CUDA; bf16 (CUDA/CPU) and full-precision MPS run unscaled.
    use = enabled and device.type == "cuda" and amp_dtype(device) == torch.float16
    return torch.amp.GradScaler("cuda", enabled=use)


# --------------------------------------------------------------------------- backbones
def tiny_bert_config(vocab_size: int, max_len: int = 128):
    from transformers import BertConfig

    return BertConfig(
        vocab_size=vocab_size,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        max_position_embeddings=max(max_len, 128),
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
    )


def build_backbone(name: str, tokenizer=None, max_len: int = 128, seed: int = 0):
    """Return a transformers encoder. `tiny` = randomly initialised 2-layer BERT (offline)."""
    from transformers import AutoModel, BertModel

    if name == TINY:
        if tokenizer is None:
            raise ValueError("tiny backbone needs the fixture tokenizer for its vocab size")
        torch.manual_seed(seed)
        return BertModel(tiny_bert_config(len(tokenizer), max_len), add_pooling_layer=False)
    return AutoModel.from_pretrained(name)


def load_tokenizer(name_or_dir: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name_or_dir)


def save_json(obj: Any, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str | os.PathLike) -> Any:
    with open(path) as f:
        return json.load(f)
