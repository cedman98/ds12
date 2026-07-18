"""Search/predict orchestration behind the API (CLAUDE.md §4).

Framework-agnostic on purpose: this holds the built engine (index + all four
retrieval models + the genre classifier) and exposes plain methods, so it can be
unit-tested without spinning up HTTP. The FastAPI layer (endpoints.py) is a thin
wrapper over this.
"""

from ..engine.boolean import search_boolean

CLASSIFIER_NAME = "logreg"   # best micro/macro-F1 in artifacts/results.json


def parse_knob(value: str | float | None) -> float | None:
    """Coerce a BM25 knob (k1/b) from the request into a float or None.

    HTML forms submit an *empty string* for a blank input, and query strings
    can carry ``k1=``; both must mean "unset" so BM25 uses its defaults
    (k1=1.5, b=0.75) rather than raising. A whitespace/blank value -> None.
    """
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    return float(value)


class SearchService:
    def __init__(self, corpus, index, vsm, bm25, quality, predictor) -> None:
        self.index = index
        self.vsm = vsm
        self.bm25 = bm25
        self.quality = quality
        self.predictor = predictor
        self.by_id = {b.doc_id: b for b in corpus}

    def _hit(self, internal_id: int, score: float) -> dict:
        b = self.by_id[self.index.external_id(internal_id)]
        return {
            "doc_id": b.doc_id,
            "title": b.title,
            "author": b.author,
            "score": round(float(score), 4),
            "genres": b.genres,
            "subjects": b.subjects,
            "average_rating": b.average_rating,
            "rating_count": b.rating_count,
            "first_publish_year": b.first_publish_year,
        }

    def search(
        self,
        q: str,
        method: str = "vsm",
        k: int = 10,
        use_champions: bool = False,
        k1: float | None = None,
        b: float | None = None,
    ) -> list[dict]:
        """Dispatch to the chosen retrieval model. Raises ValueError on a
        malformed Boolean query (endpoints turn that into a 400)."""
        if method == "boolean":
            # Boolean returns an unranked SET; we present it best-quality-first
            # using the static score g(d), since Boolean itself does not rank.
            ids = search_boolean(self.index, q)
            ids.sort(key=lambda i: self.quality.g[i], reverse=True)
            scored = [(i, self.quality.g[i]) for i in ids[:k]]
        elif method == "vsm":
            scored = self.vsm.score(q, k=k)
        elif method == "bm25":
            scored = self.bm25.score(q, k=k, k1=k1, b=b)
        elif method == "net":
            scored = self.quality.net_score(q, k=k, use_champions=use_champions)
        else:
            raise ValueError(f"unknown retrieval method: {method!r}")
        return [self._hit(i, s) for i, s in scored]

    def predict(self, description: str) -> dict:
        out = self.predictor.predict(description)
        out["classifier"] = CLASSIFIER_NAME
        return out
