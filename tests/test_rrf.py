"""Модульные проверки RRF на искусственных поисковых результатах."""

import pytest

from src.config import RetrievalConfig
from src.retrieval.hybrid_search import LexicalHit, RRFHit, VectorHit, fuse_rrf


def test_fuses_overlapping_lists_by_rank_and_preserves_scores():
    lexical = [LexicalHit("a", "doc", -0.1), LexicalHit("b", "doc", -9.0)]
    vector = [VectorHit("b", "doc", 0.2), VectorHit("c", "doc", 0.9)]

    assert fuse_rrf(lexical, vector, RetrievalConfig()) == [
        RRFHit("b", "doc", -9.0, 0.2, 1 / 62 + 1 / 61),
        RRFHit("a", "doc", -0.1, 0.0, 1 / 61),
        RRFHit("c", "doc", 0.0, 0.9, 1 / 62),
    ]


def test_duplicate_hits_keep_first_score_and_do_not_consume_ranks():
    lexical = [
        LexicalHit("a", "doc", -1.0),
        LexicalHit("a", "doc", -2.0),
        LexicalHit("b", "doc", -0.5),
    ]
    vector = [
        VectorHit("b", "doc", 0.8),
        VectorHit("b", "doc", 0.7),
        VectorHit("a", "doc", 0.6),
    ]

    score = 1 / 61 + 1 / 62
    assert fuse_rrf(lexical, vector, RetrievalConfig()) == [
        RRFHit("a", "doc", -1.0, 0.6, score),
        RRFHit("b", "doc", -0.5, 0.8, score),
    ]


def test_disjoint_lists_use_chunk_id_to_break_ties():
    lexical = [LexicalHit("z", "doc", -2.0), LexicalHit("b", "doc", -1.0)]
    vector = [VectorHit("a", "doc", 0.9), VectorHit("c", "doc", 0.5)]

    assert [hit.chunk_id for hit in fuse_rrf(lexical, vector, RetrievalConfig())] == [
        "a", "z", "b", "c",
    ]


@pytest.mark.parametrize(
    ("lexical", "vector", "expected"),
    [
        ([LexicalHit("a", "doc", -1.0)], [], RRFHit("a", "doc", -1.0, 0.0, 1 / 61)),
        ([], [VectorHit("a", "doc", 0.9)], RRFHit("a", "doc", 0.0, 0.9, 1 / 61)),
    ],
)
def test_one_empty_list(lexical, vector, expected):
    assert fuse_rrf(lexical, vector, RetrievalConfig()) == [expected]


def test_both_lists_empty():
    assert fuse_rrf([], [], RetrievalConfig()) == []


def test_uses_configured_k_and_limits_candidates_after_fusion():
    lexical = [LexicalHit("a", "doc", -2.0), LexicalHit("b", "doc", -1.0)]
    vector = [VectorHit("c", "doc", 0.9), VectorHit("b", "doc", 0.5)]
    config = RetrievalConfig(rrf_k=10, rerank_candidates=1)

    assert fuse_rrf(lexical, vector, config) == [
        RRFHit("b", "doc", -1.0, 0.5, 2 / 12),
    ]


def test_zero_candidate_limit():
    config = RetrievalConfig(rerank_candidates=0)
    assert fuse_rrf([LexicalHit("a", "doc", -1.0)], [], config) == []


def test_negative_k_is_rejected():
    with pytest.raises(ValueError, match="rrf_k"):
        fuse_rrf([LexicalHit("a", "doc", -1.0)], [], RetrievalConfig(rrf_k=-1))


@pytest.mark.parametrize(
    ("lexical", "vector"),
    [
        ([LexicalHit("a", "doc1", -1.0)], [VectorHit("a", "doc2", 0.9)]),
        ([LexicalHit("a", "doc1", -1.0), LexicalHit("a", "doc2", -0.5)], []),
    ],
)
def test_conflicting_doc_ids_are_rejected(lexical, vector):
    with pytest.raises(ValueError, match="chunk_id='a': 'doc1' и 'doc2'"):
        fuse_rrf(lexical, vector, RetrievalConfig())
