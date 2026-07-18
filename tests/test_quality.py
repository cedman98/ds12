"""Unit tests for static quality g(d), net score, and champion lists (§6)."""

import math
from types import SimpleNamespace

from src.engine.index import InvertedIndex
from src.engine.quality import Quality
from src.engine.vsm import VSM

# rating_count chosen so log10(1+rc) = 0, 1, 2  -> min-max -> 0.0, 0.5, 1.0
# average_rating 3, 4, 5                        -> min-max -> 0.0, 0.5, 1.0
# g = product -> 0.0, 0.25, 1.0
BOOKS = [
    SimpleNamespace(doc_id="A", description="wizard castle", rating_count=0, average_rating=3.0),
    SimpleNamespace(doc_id="B", description="wizard tower", rating_count=9, average_rating=4.0),
    SimpleNamespace(doc_id="C", description="dragon hoard", rating_count=99, average_rating=5.0),
]


def make():
    index = InvertedIndex.from_corpus(BOOKS)
    vsm = VSM(index)
    return vsm, Quality(vsm, BOOKS, champion_k=1)


def test_g_is_normalized_product():
    _, q = make()
    idx = q.index
    assert math.isclose(q.g[idx.internal_id("A")], 0.0, abs_tol=1e-9)
    assert math.isclose(q.g[idx.internal_id("B")], 0.25, abs_tol=1e-9)
    assert math.isclose(q.g[idx.internal_id("C")], 1.0, abs_tol=1e-9)


def test_g_in_unit_range():
    _, q = make()
    assert all(0.0 <= g <= 1.0 for g in q.g)


def test_net_is_g_plus_cosine():
    vsm, q = make()
    cos = dict(vsm.score("wizard", k=None))
    net = dict(q.net_score("wizard", k=None))
    for doc in cos:
        assert math.isclose(net[doc], q.g[doc] + cos[doc], abs_tol=1e-9)


def test_net_boost_reorders_by_quality():
    # A and B have identical cosine for "wizard" (same tf, same length), so the
    # higher-quality book B must rank first under net scoring.
    vsm, q = make()
    idx = q.index
    ranked = [idx.external_id(doc) for doc, _ in q.net_score("wizard", k=None)]
    assert ranked == ["B", "A"]


def test_champion_list_keeps_top_by_g_times_tfidf():
    # champion_k=1: for "wizard", B (g=0.25) beats A (g=0) on g·tf-idf.
    vsm, q = make()
    idx = q.index
    assert q.champions["wizard"] == [idx.internal_id("B")]


def test_champion_search_restricts_then_falls_back():
    vsm, q = make()
    idx = q.index
    # k=1 fits within the 1-doc champion set -> only B is scored.
    top1 = q.net_score("wizard", k=1, use_champions=True)
    assert [idx.external_id(d) for d, _ in top1] == ["B"]
    # k=2 exceeds the champion hits -> fall back to full postings -> A appears.
    top2 = q.net_score("wizard", k=2, use_champions=True)
    assert set(idx.external_id(d) for d, _ in top2) == {"A", "B"}
