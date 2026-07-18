"""Unit tests for the positional inverted index (CLAUDE.md §6).

Uses the Lecture-5 Frodo documents as a tiny corpus, so these df/tf values also
document what the VSM acceptance test (slice 8) will build on.
"""

from types import SimpleNamespace

from src.engine.index import InvertedIndex

# preprocess() drops stopwords and Porter-stems, so e.g. d1 ->
#   [frodo, accident, stab, sam, orc]
FRODO_DOCS = [
    SimpleNamespace(doc_id="d1", description="Frodo accidentally stabbed Sam and then some orcs"),
    SimpleNamespace(doc_id="d2", description="Frodo was stabbing regular orcs but never stabbed super orcs"),
    SimpleNamespace(doc_id="d3", description="Sam was having a barbecue with some friendly orcs"),
]


def build():
    return InvertedIndex.from_corpus(FRODO_DOCS)


def test_document_frequencies():
    idx = build()
    assert idx.num_docs == 3
    assert idx.df("orc") == 3      # in all three docs -> idf will be 0
    assert idx.df("frodo") == 2
    assert idx.df("stab") == 2
    assert idx.df("missing") == 0


def test_term_frequency_from_positions():
    idx = build()
    d2 = idx.internal_id("d2")
    assert idx.tf("orc", d2) == 2
    assert idx.tf("stab", d2) == 2
    assert idx.tf("frodo", d2) == 1


def test_positional_postings():
    idx = build()
    d2 = idx.internal_id("d2")
    # d2 terms: [frodo, stab, regular, orc, never, stab, super, orc]
    # ("never" is intentionally NOT a stopword, matching NLTK's list.)
    assert idx.postings["orc"][d2] == [3, 7]
    assert idx.postings["stab"][d2] == [1, 5]


def test_doc_lengths():
    idx = build()
    assert idx.doc_len == [5, 8, 4]
    assert idx.avgdl == (5 + 8 + 4) / 3


def test_postings_sorted_for_merge():
    # Boolean retrieval merges these; they must be ascending by construction.
    idx = build()
    ids = idx.doc_ids_for("orc")
    assert ids == sorted(ids) == [0, 1, 2]


def test_id_mapping_roundtrip():
    idx = build()
    for i in range(idx.num_docs):
        assert idx.internal_id(idx.external_id(i)) == i
    assert idx.internal_id("nope") is None


def test_persistence_roundtrip(tmp_path):
    idx = build()
    path = tmp_path / "index.pkl"
    idx.save(path)
    reloaded = InvertedIndex.load(path)
    assert reloaded.postings == idx.postings
    assert reloaded.doc_ids == idx.doc_ids
    assert reloaded.doc_len == idx.doc_len
