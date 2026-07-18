"""Unit tests for the IR evaluation metrics (CLAUDE.md §2.5, §6).

Hand-computed examples pin the definitions of P@k, R@k, and Average Precision.
"""

import math

from src.engine.evaluate import average_precision, precision_at_k, recall_at_k

RETRIEVED = ["a", "b", "c", "d", "e"]
RELEVANT = {"a", "c", "e"}          # 3 relevant, at ranks 1, 3, 5


def test_precision_at_k():
    # top-2 = [a, b]; 1 relevant of 2.
    assert precision_at_k(RETRIEVED, RELEVANT, 2) == 0.5
    # top-4 = [a, b, c, d]; 2 relevant of 4.
    assert precision_at_k(RETRIEVED, RELEVANT, 4) == 0.5


def test_recall_at_k():
    # top-3 = [a, b, c]; 2 of the 3 relevant found.
    assert math.isclose(recall_at_k(RETRIEVED, RELEVANT, 3), 2 / 3)
    # all 3 found by rank 5.
    assert recall_at_k(RETRIEVED, RELEVANT, 5) == 1.0


def test_average_precision():
    # P@1=1/1, P@3=2/3, P@5=3/5; AP = (1 + 2/3 + 3/5) / 3.
    expected = (1.0 + 2 / 3 + 3 / 5) / 3
    assert math.isclose(average_precision(RETRIEVED, RELEVANT), expected)


def test_ap_penalizes_unretrieved_relevant():
    # Only 1 of 2 relevant retrieved (at rank 1); the missing one drags AP down.
    assert math.isclose(average_precision(["a", "x", "y"], {"a", "z"}), 0.5)


def test_empty_relevant_is_zero():
    assert average_precision(RETRIEVED, set()) == 0.0
    assert recall_at_k(RETRIEVED, set(), 3) == 0.0


def test_perfect_ranking():
    assert average_precision(["a", "b"], {"a", "b"}) == 1.0
    assert precision_at_k(["a", "b"], {"a", "b"}, 2) == 1.0
