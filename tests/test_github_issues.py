"""Data preparation for scripts/train_github_issues.py (offline, on hand-written CSV files)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("sklearn")

from train_github_issues import SparseBM25, clean, load_project, top_without_self  # noqa: E402


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "issues.csv").write_text(
        'Issue id,Summary,Description\n1,login broken,"see #2, multi\nline"\n2,cannot sign in,login fails\n'
        "3,signin error,login page\n4,dark theme,colours wrong\n5,,\n")
    (tmp_path / "pairs.csv").write_text('Issue id,Duplicates\n1,"2, 99"\n2,3\n4,4\n')
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, f, repo_type: str(tmp_path / f))
    return load_project("issues.csv", "pairs.csv", "p#", 0)


def test_clean_removes_links_comments_and_issue_numbers():
    text = clean("Crash", "<!-- template -->same as #123 https://github.com/a/b/issues/9 ![img](http://x/y.png) end")
    assert text == "Crash same as end"


def test_duplicate_groups_are_transitive_and_exclude_the_query(project):
    corpus, queries, titles = project
    assert corpus.doc_ids == ["p#1", "p#2", "p#3", "p#4"]  # the empty issue is dropped
    assert {q.qid: q.relevant for q in queries} == {
        "p#1": {"p#2", "p#3"}, "p#2": {"p#1", "p#3"}, "p#3": {"p#1", "p#2"}}
    assert all(q.positive in q.relevant for q in queries)
    assert titles["p#1"] == "login broken"


def test_an_issue_never_retrieves_itself(project):
    corpus, queries, _ = project
    assert top_without_self(np.array([9.0, 1.0, 3.0, 2.0]), corpus, queries[0], 10) == ["p#3", "p#4", "p#2"]
    ranked = SparseBM25(corpus).rank(queries, 3)
    assert all(q.qid not in ranked[q.qid] for q in queries)
    assert ranked["p#1"][-1] == "p#4"  # the only report without "login"
