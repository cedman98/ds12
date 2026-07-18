"""Tests for the classification data-prep logic (§7).

These pin our own custom logic (label selection + dataset building). The
sklearn training/metrics themselves are library-tested, so we don't re-test them.
"""

from types import SimpleNamespace

from src.model.fit import LABEL_BLOCKLIST, build_dataset, select_labels


def book(doc_id, description, genres, rating_count=0, average_rating=0.0):
    return SimpleNamespace(doc_id=doc_id, description=description, genres=genres,
                           rating_count=rating_count, average_rating=average_rating)


BOOKS = [
    book("1", "desc one", ["Fiction", "Fantasy", "Audiobook"]),
    book("2", "desc two", ["Fiction", "Romance", "Novels"]),
    book("3", "desc three", ["Fantasy", "Fiction"]),
    book("4", "", ["Fiction"]),                       # no description -> dropped
    book("5", "desc five", ["Cooking"]),              # no in-label genre -> dropped
]


def test_select_labels_blocklists_non_genres():
    labels = select_labels(BOOKS, n=5)
    assert "Audiobook" not in labels and "Novels" not in labels
    assert all(b not in labels for b in LABEL_BLOCKLIST)


def test_select_labels_orders_by_frequency_and_cutoff():
    # Fiction (3) > Fantasy (2) > Romance (1); cut to 2 labels.
    assert select_labels(BOOKS, n=2) == ["Fiction", "Fantasy"]


def test_build_dataset_filters_and_sets_stratum():
    labels = ["Fiction", "Fantasy", "Romance"]
    X, Y, strat, ids = build_dataset(BOOKS, labels)
    # book 4 (no description) and book 5 (no in-label genre) are excluded.
    assert ids == ["1", "2", "3"]
    # blocklisted/out-of-set genres are stripped from the label lists.
    assert Y[0] == ["Fiction", "Fantasy"]
    assert Y[1] == ["Fiction", "Romance"]
    # stratum is the highest-ranked in-label genre (order preserved).
    assert strat == ["Fiction", "Fiction", "Fantasy"]
    assert X == ["desc one", "desc two", "desc three"]
