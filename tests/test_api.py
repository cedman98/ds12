"""Tests for the API layer (CLAUDE.md §4).

Most tests hit SearchService directly on a tiny synthetic corpus (fast, no HTTP).
One gated integration test boots the real FastAPI app when the built artifacts
are present.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.api.service import SearchService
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
