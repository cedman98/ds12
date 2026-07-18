"""Unit tests for Boolean retrieval (CLAUDE.md §6): merge primitives + evaluator."""

from types import SimpleNamespace

import pytest

from src.engine.boolean import (
    complement,
    difference,
    intersect,
    search_boolean,
    union,
)
from src.engine.index import InvertedIndex

FRODO_DOCS = [
    SimpleNamespace(doc_id="d1", description="Frodo accidentally stabbed Sam and then some orcs"),
    SimpleNamespace(doc_id="d2", description="Frodo was stabbing regular orcs but never stabbed super orcs"),
    SimpleNamespace(doc_id="d3", description="Sam was having a barbecue with some friendly orcs"),
]
# term -> internal ids:  frodo{0,1}  stab{0,1}  orc{0,1,2}  sam{0,2}  barbecue{2}


@pytest.fixture
def idx():
    return InvertedIndex.from_corpus(FRODO_DOCS)


# -- merge primitives (the graded core) -------------------------------------

def test_intersect_walks_sorted_lists():
    assert intersect([1, 3, 5, 7], [2, 3, 6, 7, 9]) == [3, 7]
    assert intersect([], [1, 2]) == []
    assert intersect([1, 2], [3, 4]) == []


def test_union_stays_sorted_and_deduped():
    assert union([1, 3, 5], [2, 3, 6]) == [1, 2, 3, 5, 6]
    assert union([], [2, 4]) == [2, 4]


def test_difference_is_and_not():
    assert difference([1, 2, 3, 4], [2, 4]) == [1, 3]
    assert difference([1, 2], []) == [1, 2]


def test_complement_over_corpus():
    assert complement([1, 3], 5) == [0, 2, 4]
    assert complement([], 3) == [0, 1, 2]
    assert complement([0, 1, 2], 3) == []


# -- evaluator --------------------------------------------------------------

def test_and(idx):
    assert search_boolean(idx, "frodo AND orc") == [0, 1]


def test_or(idx):
    assert search_boolean(idx, "frodo OR sam") == [0, 1, 2]


def test_and_not(idx):
    # orc{0,1,2} minus frodo{0,1} -> only d3
    assert search_boolean(idx, "orc AND NOT frodo") == [2]


def test_pure_not(idx):
    assert search_boolean(idx, "NOT frodo") == [2]


def test_implicit_and(idx):
    assert search_boolean(idx, "frodo orc") == search_boolean(idx, "frodo AND orc")


def test_parentheses_group(idx):
    # sam{0,2} AND (frodo{0,1} OR barbecue{2}) = {0,2}
    assert search_boolean(idx, "sam AND (frodo OR barbecue)") == [0, 2]


def test_precedence_and_binds_tighter_than_or(idx):
    # frodo AND sam -> {0}; then OR barbecue{2} -> {0,2}
    assert search_boolean(idx, "frodo AND sam OR barbecue") == [0, 2]


def test_query_terms_are_stemmed(idx):
    # "Stabbing" and "STABBED" both stem to "stab" -> {0,1}
    assert search_boolean(idx, "Stabbing") == [0, 1]
    assert search_boolean(idx, "STABBED") == [0, 1]


def test_empty_query(idx):
    assert search_boolean(idx, "   ") == []


def test_unbalanced_parentheses_raise(idx):
    with pytest.raises(ValueError):
        search_boolean(idx, "frodo AND (orc")
    with pytest.raises(ValueError):
        search_boolean(idx, "frodo )")
