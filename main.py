"""FastAPI entrypoint (CLAUDE.md §4).

The lifespan builds the whole engine once at startup — load the merged corpus,
load the persisted inverted index, construct the four retrieval models, and load
the genre classifier — then hands them to the request layer via app.state.

Run:  uv run uvicorn main:app --reload
Prereqs (the pipeline, ingest -> index -> model):
    uv run python -m src.ingest.merge --limit 300
    uv run python -m src.engine.index
    uv run python -m src.model.fit
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.endpoints import router as api_router
from src.api.pages import router as pages_router
from src.api.service import SearchService
from src.engine.bm25 import BM25
from src.engine.index import InvertedIndex
from src.engine.quality import Quality
from src.engine.vsm import VSM
from src.ingest.merge import read_corpus
from src.model.predict import GenrePredictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    corpus = read_corpus()
    index = InvertedIndex.load()
    vsm = VSM(index)
    bm25 = BM25(index)
    quality = Quality(vsm, corpus)
    predictor = GenrePredictor()
    app.state.service = SearchService(corpus, index, vsm, bm25, quality, predictor)
    print(f"engine ready: {index.num_docs} docs, {len(index.postings)} terms")
    yield
    app.state.service = None


app = FastAPI(title="DS12 Book Search & Genre Classifier", lifespan=lifespan)
app.include_router(api_router)
app.include_router(pages_router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
