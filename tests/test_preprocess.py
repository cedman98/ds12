"""Unit tests for the preprocessing pipeline (CLAUDE.md §9 slice 5).

Each test pins one stage of the pipeline, plus the property that matters most
for IR correctness: documents and queries go through the SAME function.
"""

from src.engine.preprocess import STOPWORDS, fold, preprocess, tokenize


def test_case_folding():
    assert tokenize("Frodo STABS Orc") == ["frodo", "stabs", "orc"]


def test_unicode_normalization():
    # NFKD strips accents so "Café" and "Cafe" become the same token.
    assert fold("Café Motörhead") == "cafe motorhead"
    assert tokenize("naïve résumé") == ["naive", "resume"]


def test_punctuation_is_stripped():
    assert tokenize("well-being, isn't it?! (yes)") == [
        "well", "being", "isn", "t", "it", "yes",
    ]


def test_stopwords_removed():
    terms = preprocess("the orc and a hobbit are in the shire")
    assert "the" not in terms and "and" not in terms and "are" not in terms
    assert "orc" in terms and "hobbit" in terms and "shire" in terms


def test_porter_stemming_collapses_forms():
    # The morphological collapse the mandatory Frodo VSM test relies on.
    assert preprocess("stabbed stabbing stabs") == ["stab", "stab", "stab"]
    assert preprocess("orc orcs") == ["orc", "orc"]


def test_order_is_preserved_for_positions():
    # The positional index assigns positions by enumeration, so order matters.
    assert preprocess("frodo stabs the orc") == ["frodo", "stab", "orc"]


def test_same_pipeline_for_doc_and_query():
    # A query term and the matching document term must reduce identically,
    # or they will never meet in the index (§6).
    query = preprocess("Frodo stabs orcs")
    document = preprocess("Frodo accidentally stabbed some orcs")
    for term in query:
        assert term in document, f"{term!r} failed to align doc<->query"


def test_flags_can_disable_steps():
    assert preprocess("the stabbing", remove_stopwords=False, stem=False) == [
        "the", "stabbing",
    ]


def test_empty_and_symbol_only_text():
    assert preprocess("") == []
    assert preprocess("!!! ??? ...") == []


def test_stopwords_are_lowercase_and_folded():
    # Every stopword must be storable as a folded token, else it can never match.
    assert all(w == fold(w) or "'" in w for w in STOPWORDS)
