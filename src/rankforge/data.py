"""Data loading, query-disjoint splits, BM25 hard-negative mining and PyTorch datasets.

Sources
-------
* ``synthetic`` – offline GitHub-issue fixture (used for CI / ``--tiny-smoke``). Every issue is a
  (component, symptom, environment) triple. Each concept has several surface forms (synonyms),
  and queries usually use a *different* surface form from their duplicate reports. Other issues
  that share two of three concepts — often with the query's exact words — act as lexical traps,
  so BM25 is fooled while a model that learns the synonym mapping is not.
* ``jsonl`` – rows ``{"query", "positive", "group"?}`` from a local file.
* ``hf`` – a HuggingFace pair dataset (default ``sentence-transformers/codesearchnet``).

All sources produce the same structures:
``Corpus`` (doc_id -> text, doc_id -> group) and a list of ``Query`` objects whose ``relevant``
set holds every duplicate document of the same group.
"""
from __future__ import annotations

import itertools
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Hashable, Iterable, Sequence

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from torch.utils.data import Dataset

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def bm25_tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


# --------------------------------------------------------------------------- structures
@dataclass
class Corpus:
    doc_ids: list[str]
    texts: list[str]
    groups: list[int]

    def __post_init__(self):
        self.index = {d: i for i, d in enumerate(self.doc_ids)}

    def __len__(self) -> int:
        return len(self.doc_ids)


@dataclass
class Query:
    qid: str
    text: str
    group: int
    positive: str                      # one canonical positive doc_id (used for training)
    relevant: set[str] = field(default_factory=set)  # all duplicates (used for evaluation)


@dataclass
class RetrievalData:
    corpus: Corpus
    train: list[Query]
    test: list[Query]


# --------------------------------------------------------------------------- synthetic fixture
_COMPONENTS = [
    ["login", "signin", "authentication"], ["database", "db", "datastore"],
    ["cache", "memoizer", "lru"], ["scheduler", "cron", "jobrunner"],
    ["uploader", "fileupload", "attachments"], ["websocket", "socket", "realtime"],
    ["parser", "tokenizer", "lexer"], ["renderer", "templating", "views"],
    ["router", "routing", "urlconf"], ["logger", "logging", "telemetry"],
    ["installer", "setup", "bootstrap"], ["exporter", "csvexport", "download"],
    ["search", "indexer", "lookup"], ["payments", "billing", "checkout"],
    ["notifications", "alerts", "push"], ["migrations", "schema", "alembic"],
    ["dashboard", "admin", "console"], ["api", "endpoint", "rest"],
    ["queue", "broker", "kafka"], ["thumbnailer", "imageresize", "resizer"],
    ["sessions", "cookies", "tokens"], ["config", "settings", "env"],
    ["cli", "terminal", "commandline"], ["plugin", "extension", "addon"],
]
_SYMPTOMS = [
    ["crashes", "segfaults", "aborts"], ["hangs", "freezes", "deadlocks"],
    ["leaks", "bloats", "oom"], ["slow", "laggy", "sluggish"],
    ["timeout", "timesout", "expires"], ["corrupts", "mangles", "garbles"],
    ["duplicates", "repeats", "doubles"], ["ignores", "skips", "drops"],
    ["rejects", "denies", "forbids"], ["misorders", "shuffles", "unsorted"],
    ["blank", "empty", "missing"], ["overflows", "truncates", "clips"],
    ["flaky", "intermittent", "sporadic"], ["unicode", "encoding", "utf8"],
    ["race", "concurrency", "threadsafety"], ["retries", "loops", "spins"],
    ["warning", "deprecation", "deprecated"], ["404", "notfound", "unreachable"],
    ["typeerror", "nullpointer", "undefined"], ["stale", "outdated", "unrefreshed"],
]
_ENVS = [
    ["windows", "win32", "win11"], ["macos", "osx", "darwin"],
    ["linux", "ubuntu", "debian"], ["docker", "container", "k8s"],
    ["python312", "py312", "cpython"], ["arm64", "aarch64", "m1"],
    ["firefox", "gecko", "mozilla"], ["chrome", "chromium", "blink"],
    ["ci", "githubactions", "pipeline"], ["staging", "preprod", "qa"],
]
_FILLER = ("please help this seems broken after the latest update we see it in the log "
           "trace below when running version steps to reproduce expected actual behaviour "
           "happens every time since upgrading any idea thanks").split()
_DOC_TEMPLATES = [
    "bug {c} {s} on {e} . {f}",
    "the {c} module {s} when running on {e} . {f}",
    "{e} : {c} {s} . {f}",
    "after upgrade {c} {s} ( {e} ) {f}",
]
_CONTRAST = ["but {c2} works fine", "; {c2} is unaffected", "( {c2} still ok )"]
_QUERY_TEMPLATES = ["{c} {s} {e}", "{c} {s} on {e}", "why does {c} get {s} on {e}"]


def _surface(concept: list[str], avoid: str | None, rng: random.Random, p_switch: float) -> str:
    if avoid is not None and rng.random() < p_switch:
        return rng.choice([w for w in concept if w != avoid])
    return avoid if avoid is not None else rng.choice(concept)


def make_synthetic(n_issues: int = 1500, docs_per_issue: int = 2, seed: int = 13,
                   p_switch: float = 0.75, p_contrast: float = 0.6) -> tuple[Corpus, list[Query]]:
    """`p_contrast`: chance a report also names a *sibling* component that "works fine".
    When the sibling issue (c2, s, e) exists, its reports name `c` as the healthy one, so the two
    documents have near-identical bags of words and differ only in which component is broken —
    a role-binding distinction that rewards query-document interaction (the cross-encoder)."""
    rng = random.Random(seed)
    triples = [(c, s, e) for c in range(len(_COMPONENTS)) for s in range(len(_SYMPTOMS))
               for e in range(len(_ENVS))]
    rng.shuffle(triples)
    triples = triples[:n_issues]
    by_se: dict[tuple[int, int], list[int]] = {}
    for c, s, e in triples:
        by_se.setdefault((s, e), []).append(c)

    doc_ids, texts, groups, queries = [], [], [], []
    for g, (c, s, e) in enumerate(triples):
        qc, qs, qe = (rng.choice(_COMPONENTS[c]), rng.choice(_SYMPTOMS[s]), rng.choice(_ENVS[e]))
        q_text = rng.choice(_QUERY_TEMPLATES).format(c=qc, s=qs, e=qe)
        rel = set()
        for k in range(docs_per_issue):
            text = rng.choice(_DOC_TEMPLATES).format(
                c=_surface(_COMPONENTS[c], qc, rng, p_switch),
                s=_surface(_SYMPTOMS[s], qs, rng, p_switch),
                e=_surface(_ENVS[e], qe, rng, p_switch),
                f=" ".join(rng.sample(_FILLER, 6)),
            )
            if rng.random() < p_contrast:
                siblings = [x for x in by_se[(s, e)] if x != c]
                c2 = rng.choice(siblings) if siblings else rng.randrange(len(_COMPONENTS))
                if c2 != c:
                    text += " " + rng.choice(_CONTRAST).format(c2=rng.choice(_COMPONENTS[c2]))
            did = f"d{g}_{k}"
            doc_ids.append(did)
            texts.append(text)
            groups.append(g)
            rel.add(did)
        queries.append(Query(qid=f"q{g}", text=q_text, group=g, positive=f"d{g}_0", relevant=rel))
    return Corpus(doc_ids, texts, groups), queries


# --------------------------------------------------------------------------- real sources
def _pairs_to_retrieval(rows: Iterable[tuple[str, str, Hashable | None]]
                        ) -> tuple[Corpus, list[Query]]:
    """Build a corpus and queries from ``(query, document, group or None)`` rows.

    Identical documents are stored once. Rows that share a group label *or* a document are merged
    into one group (transitively), so every query lists all of its duplicates as relevant and a
    group-level split can never put the same document on both sides.
    """
    parent: list[int] = []

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    label_row: dict[Hashable, int] = {}
    doc_index: dict[str, int] = {}
    doc_row: list[int] = []
    kept: list[tuple[str, int]] = []
    for query, doc, label in rows:
        query, doc = query.strip(), doc.strip()
        if not query or not doc:
            continue
        r = len(kept)
        parent.append(r)
        if doc not in doc_index:
            doc_index[doc] = len(doc_row)
            doc_row.append(r)
        kept.append((query, doc_index[doc]))
        links = [doc_row[doc_index[doc]]]
        if label is not None:
            links.append(label_row.setdefault(label, r))
        for other in links:
            a, b = find(r), find(other)
            parent[max(a, b)] = min(a, b)

    doc_ids = [f"d{i}" for i in range(len(doc_row))]
    groups = [find(r) for r in doc_row]
    relevant: dict[int, set[str]] = {}
    for did, g in zip(doc_ids, groups):
        relevant.setdefault(g, set()).add(did)
    queries = [Query(f"q{r}", text, find(r), doc_ids[d], set(relevant[find(r)]))
               for r, (text, d) in enumerate(kept)]
    return Corpus(doc_ids, list(doc_index), groups), queries


def load_jsonl_pairs(path: str | Path, max_rows: int | None = None) -> tuple[Corpus, list[Query]]:
    """Rows ``{"query", "positive", "group"?}``; ``group`` may be any string or integer."""
    def rows():
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_rows and i >= max_rows:
                    break
                if line.strip():
                    row = json.loads(line)
                    group = row.get("group")
                    # str(): 1 and "1" are the same label
                    yield row["query"], row["positive"], None if group is None else str(group)

    return _pairs_to_retrieval(rows())


def load_hf_pairs(name: str, query_field: str, doc_field: str,
                  max_rows: int) -> tuple[Corpus, list[Query]]:
    from datasets import load_dataset  # optional dependency

    ds = load_dataset(name, split="train", streaming=True)
    return _pairs_to_retrieval((str(row[query_field]), str(row[doc_field]), None)
                               for row in itertools.islice(ds, max_rows))


def split_queries(queries: Sequence[Query], test_fraction: float, seed: int
                  ) -> tuple[list[Query], list[Query]]:
    """Split by *group* so no issue (and no query text) appears in both train and test."""
    groups = sorted({q.group for q in queries})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_test = max(1, int(round(len(groups) * test_fraction)))
    test_groups = set(groups[:n_test])
    train = [q for q in queries if q.group not in test_groups]
    test = [q for q in queries if q.group in test_groups]
    test_texts = {q.text for q in test}
    train = [q for q in train if q.text not in test_texts]  # strict: zero query-text overlap
    return train, test


def load_data(cfg: dict) -> RetrievalData:
    dcfg = cfg["data"]
    src = dcfg["source"]
    if src == "synthetic":
        corpus, queries = make_synthetic(dcfg["n_issues"], dcfg["docs_per_issue"], cfg["seed"])
    elif src == "jsonl":
        if not dcfg.get("jsonl_path"):
            raise ValueError("data.source=jsonl needs data.jsonl_path (or --jsonl-path)")
        corpus, queries = load_jsonl_pairs(dcfg["jsonl_path"], dcfg.get("jsonl_max_rows"))
    elif src == "hf":
        corpus, queries = load_hf_pairs(dcfg["hf_dataset"], dcfg["hf_query_field"],
                                        dcfg["hf_doc_field"], dcfg["hf_max_rows"])
    else:
        raise ValueError(f"unknown data source {src!r}")
    train, test = split_queries(queries, dcfg["test_fraction"], cfg["seed"])
    return RetrievalData(corpus, train, test)


# --------------------------------------------------------------------------- BM25
class BM25Index:
    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        self.bm25 = BM25Okapi([bm25_tokenize(t) for t in corpus.texts])

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(bm25_tokenize(query)), dtype=np.float32)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        s = self.scores(query)
        top = np.argsort(-s, kind="stable")[:k]
        return [(self.corpus.doc_ids[i], float(s[i])) for i in top]


def mine_hard_negatives(bm25: BM25Index, queries: Sequence[Query], n_neg: int, depth: int,
                        seed: int = 0) -> dict[str, list[str]]:
    """For each query take the highest-BM25 documents that are NOT duplicates of it.

    Documents of the query's own group (all duplicates) are excluded, so negatives are lexically
    similar but semantically different — exactly what a keyword matcher confuses.
    Queries with too few lexical candidates are topped up with random non-duplicate documents.
    """
    rng = random.Random(seed)
    corpus = bm25.corpus
    out: dict[str, list[str]] = {}
    for q in queries:
        negs = []
        for did, score in bm25.search(q.text, depth):
            if corpus.groups[corpus.index[did]] == q.group or score <= 0:
                continue
            negs.append(did)
            if len(negs) == n_neg:
                break
        while len(negs) < n_neg:
            did = corpus.doc_ids[rng.randrange(len(corpus))]
            if corpus.groups[corpus.index[did]] != q.group and did not in negs:
                negs.append(did)
        out[q.qid] = negs
    return out


# --------------------------------------------------------------------------- tiny tokenizer fixture
def build_tiny_tokenizer(texts: Sequence[str], out_dir: str | Path):
    """Word-level BERT tokenizer built from the fixture corpus (fully offline)."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    words = sorted({w for t in texts for w in bm25_tokenize(t)} | set(".,:()?!"))
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocab = {w: i for i, w in enumerate(specials + words)}
    core = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    core.normalizer = normalizers.BertNormalizer(lowercase=True)
    core.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    cls_id, sep_id = vocab["[CLS]"], vocab["[SEP]"]
    core.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)])
    tok = PreTrainedTokenizerFast(
        tokenizer_object=core, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
        sep_token="[SEP]", mask_token="[MASK]",
        model_input_names=["input_ids", "token_type_ids", "attention_mask"])
    tok.save_pretrained(out_dir)
    return tok


# --------------------------------------------------------------------------- torch datasets
class ContrastiveDataset(Dataset):
    """Yields (query, positive, [hard negatives], group) for InfoNCE training."""

    def __init__(self, queries: Sequence[Query], corpus: Corpus,
                 hard_negs: dict[str, list[str]] | None = None):
        self.queries = list(queries)
        self.corpus = corpus
        self.hard_negs = hard_negs or {}

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, i: int) -> dict:
        q = self.queries[i]
        text = lambda d: self.corpus.texts[self.corpus.index[d]]  # noqa: E731
        negs = self.hard_negs.get(q.qid, [])
        return {
            "query": q.text,
            "positive": text(q.positive),
            "negatives": [text(d) for d in negs],
            "neg_groups": [self.corpus.groups[self.corpus.index[d]] for d in negs],
            "group": q.group,
        }


def make_contrastive_collate(tokenizer, max_q: int, max_d: int):
    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        queries = [b["query"] for b in batch]
        docs = [b["positive"] for b in batch]
        doc_groups = [b["group"] for b in batch]
        for b in batch:
            docs.extend(b["negatives"])
            doc_groups.extend(b["neg_groups"])
        q = tokenizer(queries, padding=True, truncation=True, max_length=max_q, return_tensors="pt")
        d = tokenizer(docs, padding=True, truncation=True, max_length=max_d, return_tensors="pt")
        return {
            "q_input_ids": q["input_ids"], "q_attention_mask": q["attention_mask"],
            "d_input_ids": d["input_ids"], "d_attention_mask": d["attention_mask"],
            "q_groups": torch.tensor([b["group"] for b in batch]),
            "d_groups": torch.tensor(doc_groups),
        }

    return collate


class PairDataset(Dataset):
    """(query, document, label) pairs for the cross-encoder."""

    def __init__(self, pairs: Sequence[tuple[str, str, float]]):
        self.pairs = list(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int):
        return self.pairs[i]


def make_pair_collate(tokenizer, max_len: int):
    def collate(batch):
        qs, ds, ys = zip(*batch)
        enc = tokenizer(list(qs), list(ds), padding=True, truncation="longest_first",
                        max_length=max_len, return_tensors="pt")
        enc["labels"] = torch.tensor(ys, dtype=torch.float32)
        return dict(enc)

    return collate
