"""Unit tests for BM25 (CLAUDE.md §6, Lecture 6).

Uses the Frodo corpus (doc lengths [5, 8, 4], avgdl = 17/3) and hand-computed
scores so the formula and both knobs are pinned.
"""

import math
from types import SimpleNamespace

from src.engine.bm25 import BM25
from src.engine.index import InvertedIndex

FRODO_DOCS = [
    SimpleNamespace(doc_id="d1", description="Frodo accidentally stabbed Sam and then some orcs"),
    SimpleNamespace(doc_id="d2", description="Frodo was stabbing regular orcs but never stabbed super orcs"),
    SimpleNamespace(doc_id="d3", description="Sam was having a barbecue with some friendly orcs"),
]
IDF = math.log10(3 / 2)          # idf(frodo) = idf(stab) = 0.17609
AVGDL = (5 + 8 + 4) / 3


def bm25():
    return BM25(InvertedIndex.from_corpus(FRODO_DOCS))


def _score_of(results, index, doc_id):
    internal = index.internal_id(doc_id)
    return dict(results).get(internal, 0.0)


def test_idf_matches_vsm_idf():
    m = bm25()
    assert m.idf("orc") == 0.0
    assert math.isclose(m.idf("frodo"), 0.176, abs_tol=1e-3)


def test_scores_match_hand_computation():
    # query "frodo": f=1 in both d1 (|D|=5) and d2 (|D|=8), k1=1.5, b=0.75.
    def expected(dl):
        denom = 1 + 1.5 * (1 - 0.75 + 0.75 * dl / AVGDL)
        return IDF * (1 * (1.5 + 1)) / denom

    m = bm25()
    res = m.score("frodo", k=None)
    assert math.isclose(_score_of(res, m.index, "d1"), expected(5), abs_tol=1e-6)
    assert math.isclose(_score_of(res, m.index, "d2"), expected(8), abs_tol=1e-6)


def test_ranking_prefers_shorter_doc():
    # Same tf, so the shorter document (d1) wins under length normalization.
    m = bm25()
    ranked = [m.index.external_id(doc) for doc, _ in m.score("frodo", k=None)]
    assert ranked == ["d1", "d2"]        # d3 has no 'frodo' -> absent


def test_zero_idf_term_scores_nothing():
    # 'orc' is in every doc -> idf 0 -> no results.
    assert bm25().score("orc", k=None) == []


def test_b_zero_disables_length_normalization():
    # With b=0 the |D| term vanishes, so d1 and d2 (equal tf) tie exactly at idf.
    m = bm25()
    res = dict(m.score("frodo", k=None, b=0.0))
    d1 = res[m.index.internal_id("d1")]
    d2 = res[m.index.internal_id("d2")]
    assert math.isclose(d1, d2, abs_tol=1e-9)
    assert math.isclose(d1, IDF, abs_tol=1e-9)   # (k1+1)/(1+k1) = 1 -> just idf


def test_k1_zero_ignores_term_frequency():
    # 'stab' has tf=2 in d2 and tf=1 in d1; with k1=0, tf is ignored -> both idf.
    m = bm25()
    res = dict(m.score("stab", k=None, k1=0.0))
    d1 = res[m.index.internal_id("d1")]
    d2 = res[m.index.internal_id("d2")]
    assert math.isclose(d1, IDF, abs_tol=1e-9)
    assert math.isclose(d2, IDF, abs_tol=1e-9)


def test_higher_k1_rewards_repeated_terms():
    # 'stab' tf=2 in d2 vs tf=1 in d1. Raising k1 should widen d2's advantage on
    # the raw tf component (isolate it with b=0 to remove length effects).
    m = bm25()
    lo = dict(m.score("stab", k=None, k1=0.5, b=0.0))
    hi = dict(m.score("stab", k=None, k1=3.0, b=0.0))
    d1, d2 = m.index.internal_id("d1"), m.index.internal_id("d2")
    assert (hi[d2] - hi[d1]) > (lo[d2] - lo[d1])
