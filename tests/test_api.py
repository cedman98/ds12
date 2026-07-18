"""Tests for the API layer (CLAUDE.md §4).

Most tests hit SearchService directly on a tiny synthetic corpus (fast, no HTTP).
One gated integration test boots the real FastAPI app when the built artifacts
are present.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.api.service import SearchService, parse_knob
from src.engine.bm25 import BM25
from src.engine.index import InvertedIndex
from src.engine.quality import Quality
from src.engine.vsm import VSM

CORPUS = [
    SimpleNamespace(doc_id="A", title="The Hobbit", author="Tolkien",
                    description="wizard dragon adventure", genres=["Fantasy"],
                    subjects=["Middle Earth"], average_rating=4.5,
                    rating_count=1000, first_publish_year=1937),
    SimpleNamespace(doc_id="B", title="Wizard School", author="Roe",
                    description="wizard school magic", genres=["Fantasy"],
                    subjects=[], average_rating=4.0, rating_count=10,
                    first_publish_year=2001),
    SimpleNamespace(doc_id="C", title="Paris Love", author="Dupont",
                    description="paris romance love", genres=["Romance"],
                    subjects=[], average_rating=5.0, rating_count=500,
                    first_publish_year=2010),
]


class StubPredictor:
    def predict(self, description):
        return {"predicted": ["Fantasy"], "ranked": [("Fantasy", 1.2), ("Romance", -0.3)]}


@pytest.fixture
def service():
    index = InvertedIndex.from_corpus(CORPUS)
    vsm = VSM(index)
    return SearchService(CORPUS, index, vsm, BM25(index),
                         Quality(vsm, CORPUS, champion_k=5), StubPredictor())


def test_vsm_search_returns_ranked_hits(service):
    hits = service.search("wizard", method="vsm", k=10)
    ids = [h["doc_id"] for h in hits]
    assert set(ids) == {"A", "B"}                 # C has no 'wizard'
    assert all(h["score"] > 0 for h in hits)
    assert hits[0]["title"] and "genres" in hits[0]   # metadata is attached


def test_bm25_knobs_are_accepted(service):
    hits = service.search("wizard", method="bm25", k=5, k1=1.2, b=0.5)
    assert {h["doc_id"] for h in hits} == {"A", "B"}


def test_parse_knob_blank_is_none():
    # A blank form field / empty query param must mean "use the BM25 default",
    # not crash. None passes straight through to BM25's own defaults.
    assert parse_knob("") is None
    assert parse_knob("   ") is None
    assert parse_knob(None) is None


def test_parse_knob_numeric():
    assert parse_knob("1.5") == 1.5
    assert parse_knob("0") == 0.0
    assert parse_knob(0.75) == 0.75


def test_parse_knob_garbage_raises_valueerror():
    with pytest.raises(ValueError):
        parse_knob("abc")


def test_bm25_blank_knobs_fall_back_to_defaults(service):
    # Reproduces the reported bug: blank k1/b must not break BM25.
    hits = service.search("wizard", method="bm25", k=5,
                          k1=parse_knob(""), b=parse_knob(""))
    assert {h["doc_id"] for h in hits} == {"A", "B"}


def test_boolean_returns_set_ordered_by_quality(service):
    hits = service.search("wizard AND dragon", method="boolean")
    assert [h["doc_id"] for h in hits] == ["A"]


def test_net_search_boosts_quality(service):
    # A and B both match 'wizard'; A has far more ratings -> higher net.
    hits = service.search("wizard", method="net", k=5, use_champions=True)
    assert hits[0]["doc_id"] == "A"


def test_malformed_boolean_raises_valueerror(service):
    with pytest.raises(ValueError):
        service.search("wizard AND (", method="boolean")


def test_predict_passes_through(service):
    out = service.predict("a young wizard")
    assert out["predicted"] == ["Fantasy"]
    assert out["classifier"] == "logreg"


# -- gated HTTP integration test -------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
_ARTIFACTS_READY = (
    (ROOT / "data/processed/corpus.parquet").exists()
    and (ROOT / "data/processed/index.pkl").exists()
    and (ROOT / "src/model/artifacts/logreg.joblib").exists()
)


@pytest.mark.skipif(not _ARTIFACTS_READY, reason="built corpus/index/model not present")
def test_http_endpoints_end_to_end():
    from fastapi.testclient import TestClient

    import main

    with TestClient(main.app) as client:
        r = client.get("/search", params={"q": "wizard school magic", "method": "net", "k": 5})
        assert r.status_code == 200
        assert r.json()["count"] > 0

        r = client.post("/predict-genres", json={"description": "a young wizard at a magic school"})
        assert r.status_code == 200
        assert r.json()["predicted"]

        r = client.get("/search", params={"q": "wizard AND (", "method": "boolean"})
        assert r.status_code == 400

        # blank k1/b (as a browser form submits them) must be accepted, not 422
        r = client.get("/search", params={"q": "wizard school", "method": "bm25",
                                          "k1": "", "b": ""})
        assert r.status_code == 200
        assert r.json()["count"] > 0
