"""The canonical Book record — the single schema every source is mapped into.

Both ingestion paths (Goodreads CSV, Open Library API) normalize into this shape,
and merge.py reconciles them into one corpus (CLAUDE.md §2.1, §5). `description`
is the field the retrieval engine indexes; `genres` is the classification label.
"""

from dataclasses import dataclass, field


@dataclass
class Book:
    doc_id: str                       # stable id; from Goodreads `bookId`
    title: str
    author: str
    description: str                  # merged text; the indexed field
    genres: list[str]                 # multi-label, ORDERED by Goodreads shelf
    #                                   popularity (position = rank; no vote
    #                                   counts exist in this dataset)
    subjects: list[str]               # from Open Library; [] until enriched
    average_rating: float
    rating_count: int
    num_pages: int | None
    first_publish_year: int | None
    isbn13: str | None
    source_flags: dict = field(default_factory=dict)   # provenance, see merge

    @property
    def top_genre(self) -> str | None:
        # "top-voted genre" of CLAUDE.md §7 becomes first-listed, since the
        # dataset ranks shelves by popularity but ships no vote counts.
        return self.genres[0] if self.genres else None
