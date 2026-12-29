"""Real-data loaders: duplicates must be labelled as such and never cross the split."""
import json

import pytest

from rankforge.common import load_config
from rankforge.cross_encoder import build_rerank_pairs
from rankforge.data import load_data, load_jsonl_pairs, split_queries


@pytest.fixture
def load(tmp_path):
    def _load(rows):
        path = tmp_path / "pairs.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows))
        return load_jsonl_pairs(path)
    return _load


def test_rows_sharing_a_group_are_all_relevant(load):
    corpus, queries = load([{"query": "a", "positive": "doc A", "group": 1},
                            {"query": "b", "positive": "doc B", "group": 1},
                            {"query": "c", "positive": "doc C", "group": 2}])
    assert [q.relevant for q in queries] == [{"d0", "d1"}, {"d0", "d1"}, {"d2"}]
    # so the reranker is never taught that a duplicate is a negative
    pairs = build_rerank_pairs(queries, corpus, {q.qid: corpus.doc_ids for q in queries}, n_neg=3)
    assert ("a", "doc B", 1.0) in pairs and ("a", "doc B", 0.0) not in pairs


def test_shared_document_without_group_stays_on_one_side_of_the_split(load):
    rows = [{"query": f"q{i} {v}", "positive": f"doc {i}"} for i in range(20) for v in "ab"]
    corpus, queries = load(rows)
    assert len(corpus) == 20
    assert all(corpus.groups[corpus.index[q.positive]] == q.group for q in queries)
    train, test = split_queries(queries, 0.3, seed=0)
    assert train and test
    assert not {q.positive for q in train} & {q.positive for q in test}


def test_groups_linked_by_a_document_are_merged_transitively(load):
    _, queries = load([{"query": "a", "positive": "A", "group": "x"},
                       {"query": "b", "positive": "B", "group": "y"},
                       {"query": "c", "positive": "B", "group": "z"},
                       {"query": "d", "positive": "A", "group": "z"}])
    assert len({q.group for q in queries}) == 1
    assert all(q.relevant == {"d0", "d1"} for q in queries)


def test_row_numbers_do_not_collide_with_group_labels(load):
    _, queries = load([{"query": "a", "positive": "A"}, {"query": "b", "positive": "B", "group": 0}])
    assert queries[0].group != queries[1].group


def test_jsonl_source_without_path_is_a_clear_error():
    cfg = load_config("configs/default.yaml")
    cfg["data"]["source"] = "jsonl"
    with pytest.raises(ValueError, match="jsonl_path"):
        load_data(cfg)
