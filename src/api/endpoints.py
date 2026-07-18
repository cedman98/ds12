"""JSON API endpoints: /search and /predict-genres (CLAUDE.md §4)."""

import time

from fastapi import APIRouter, HTTPException, Query, Request

from .models import (
    GenreScore,
    PredictRequest,
    PredictResponse,
    SearchHit,
    SearchMethod,
    SearchResponse,
)
from .service import SearchService, parse_knob

router = APIRouter()


def get_service(request: Request) -> SearchService:
    return request.app.state.service


@router.get("/search", response_model=SearchResponse)
def search(
    request: Request,
    q: str = Query(..., min_length=1, description="query string"),
    method: SearchMethod = SearchMethod.vsm,
    k: int = Query(10, ge=1, le=100),
    use_champions: bool = Query(False, description="net only: champion-list speedup"),
    k1: str | None = Query(None, description="bm25 term-freq saturation (blank = default 1.5)"),
    b: str | None = Query(None, description="bm25 length normalization (blank = default 0.75)"),
) -> SearchResponse:
    service = get_service(request)
    t0 = time.perf_counter()
    try:
        # Blank knob -> None -> BM25 falls back to its defaults (see parse_knob).
        hits = service.search(q, method.value, k, use_champions,
                              parse_knob(k1), parse_knob(b))
    except ValueError as exc:               # malformed Boolean query or bad k1/b
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    elapsed = (time.perf_counter() - t0) * 1000
    return SearchResponse(
        query=q,
        method=method,
        count=len(hits),
        elapsed_ms=round(elapsed, 2),
        used_champions=use_champions and method is SearchMethod.net,
        results=[SearchHit(**h) for h in hits],
    )


@router.post("/predict-genres", response_model=PredictResponse)
def predict_genres(request: Request, body: PredictRequest) -> PredictResponse:
    service = get_service(request)
    out = service.predict(body.description)
    return PredictResponse(
        classifier=out["classifier"],
        predicted=out["predicted"],
        ranked=[GenreScore(genre=g, score=s) for g, s in out["ranked"]],
    )
