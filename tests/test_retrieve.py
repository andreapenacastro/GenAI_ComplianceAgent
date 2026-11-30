from pathlib import Path

import pytest

from src.retrieve import Index, load_chunks, rrf_fuse

FIXTURE = Path(__file__).parent / "fixtures" / "fake_chunks.jsonl"


def test_rrf_prefers_items_ranked_high_in_both_lists():
    fused = rrf_fuse([[1, 2, 3], [3, 1, 2]])
    assert [i for i, _ in fused][:2] == [1, 3]


@pytest.fixture(scope="module")
def index():
    return Index(load_chunks(FIXTURE))


def test_emotion_recognition_returns_art5(index):
    res = index.search("Is emotion recognition in the workplace allowed?", k=3)
    assert res[0].doc_id == "AIA-Art5"


def test_default_filter_excludes_original(index):
    res = index.search("When do high-risk obligations apply?", k=10)
    assert res and all(c.version == "consolidated" for c in res)


def test_original_reachable_via_filter(index):
    res = index.search("When do high-risk obligations apply?", filters={"version": "original"}, k=10)
    assert res and all(c.version == "original" for c in res)


def test_any_version_returns_both(index):
    res = index.search("high-risk obligations apply from", filters={"version": "any"}, k=20, rerank=False)
    assert {"original", "consolidated"} <= {c.version for c in res}


def test_fine_question_finds_art99(index):
    res = index.search("What is the maximum fine for a prohibited practice?", k=3)
    assert "AIA-Art99" in [c.doc_id for c in res]
