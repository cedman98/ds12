"""Pydantic request/response models for the JSON API (CLAUDE.md §4)."""

from enum import Enum

from pydantic import BaseModel, Field


class SearchMethod(str, Enum):
    """The retrieval models the user can switch between (§2.4 + our net score)."""
    boolean = "boolean"
    vsm = "vsm"
    bm25 = "bm25"
    net = "net"


class SearchHit(BaseModel):
    doc_id: str
    title: str
    author: str
    score: float
    genres: list[str]
    subjects: list[str]
    average_rating: float
    rating_count: int
    first_publish_year: int | None


class SearchResponse(BaseModel):
    query: str
    method: SearchMethod
    count: int
    elapsed_ms: float
    used_champions: bool
    results: list[SearchHit]


class PredictRequest(BaseModel):
    description: str = Field(min_length=1)


class GenreScore(BaseModel):
    genre: str
    score: float


class PredictResponse(BaseModel):
    classifier: str
    predicted: list[str]
    ranked: list[GenreScore]
