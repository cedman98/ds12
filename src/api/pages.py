"""Jinja2 HTML UI: /ui/search and /ui/predict (CLAUDE.md §4).

The visible "working web prototype" (§2.6). These reuse the same SearchService
as the JSON API, so the UI and the API can never drift apart.
"""

import time
from pathlib import Path

from fastapi import APIRouter, Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from .models import SearchMethod
from .service import SearchService, parse_knob

TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
router = APIRouter()


def get_service(request: Request) -> SearchService:
    return request.app.state.service


@router.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    return RedirectResponse(url="/ui/search")


@router.get("/ui/search", response_class=HTMLResponse, include_in_schema=False)
def ui_search(
    request: Request,
    q: str = "",
    method: SearchMethod = SearchMethod.vsm,
    k: int = Query(10, ge=1, le=100),
    use_champions: bool = False,
    k1: str | None = None,
    b: str | None = None,
) -> HTMLResponse:
    service = get_service(request)
    results, elapsed_ms, error, count = [], None, None, 0
    if q.strip():
        try:
            t0 = time.perf_counter()
            # Blank knob -> None -> BM25 uses its defaults (see parse_knob).
            results = service.search(q, method.value, k, use_champions,
                                     parse_knob(k1), parse_knob(b))
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            count = len(results)
        except ValueError as exc:
            error = str(exc)
    return TEMPLATES.TemplateResponse(request, "search.html", {
        "page": "search", "q": q, "method": method.value,
        "methods": [m.value for m in SearchMethod], "k": k,
        "use_champions": use_champions,
        "used_champions": use_champions and method is SearchMethod.net,
        "k1": k1, "b": b, "results": results, "count": count,
        "elapsed_ms": elapsed_ms, "error": error,
        "num_docs": service.index.num_docs,
    })


@router.get("/ui/predict", response_class=HTMLResponse, include_in_schema=False)
def ui_predict_form(request: Request) -> HTMLResponse:
    return TEMPLATES.TemplateResponse(request, "predict.html", {
        "page": "predict", "description": "", "predicted": None, "ranked": None,
    })


@router.post("/ui/predict", response_class=HTMLResponse, include_in_schema=False)
def ui_predict(request: Request, description: str = Form("")) -> HTMLResponse:
    service = get_service(request)
    out = service.predict(description) if description.strip() else {"predicted": None, "ranked": None, "classifier": None}
    return TEMPLATES.TemplateResponse(request, "predict.html", {
        "page": "predict", "description": description,
        "predicted": out["predicted"], "ranked": out["ranked"],
        "classifier": out.get("classifier"),
    })
