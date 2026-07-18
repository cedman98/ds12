"""Positional inverted index — the data structure every retrieval model reads.

Layout (CLAUDE.md §6):
    term  ->  {internal_doc_id: [pos1, pos2, ...]}
Each document is assigned an internal integer id 0..N-1. Postings are keyed on
those integers and, by construction, stored in ascending doc-id order — which is
exactly what Boolean retrieval's sorted-list merge relies on (§6: "the lecture
point is the merge algorithm"), and what makes per-doc arrays (lengths) O(1).

Because postings are *positional*, term frequency comes for free:
    tf(t, d) == len(postings[t][d])
so there is no separate tf store. We keep `doc_len` (token count per doc) for
BM25's |D| / avgdl, and derive df(t) = len(postings[t]) (slide: df per term).

The index holds only term structure and the id<->doc_id mapping; Book metadata
(title, ratings, g(d)) lives with the corpus at serve time.
"""

import pickle
from pathlib import Path

from .preprocess import preprocess

REPO_ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = REPO_ROOT / "data" / "processed" / "index.pkl"


class InvertedIndex:
    def __init__(
        self,
        doc_ids: list[str],
        postings: dict[str, dict[int, list[int]]],
        doc_len: list[int],
    ) -> None:
        self.doc_ids = doc_ids                 # internal id -> external doc_id
        self.postings = postings               # term -> {doc_id: [positions]}
        self.doc_len = doc_len                 # internal id -> token count
        self._ext2int = {ext: i for i, ext in enumerate(doc_ids)}
        self._total_len = sum(doc_len)

    # -- construction --------------------------------------------------------

    @classmethod
    def from_corpus(cls, books) -> "InvertedIndex":
        """Build the index by running each book's indexed text through the SAME
        preprocessing pipeline used for queries (§6)."""
        doc_ids: list[str] = []
        postings: dict[str, dict[int, list[int]]] = {}
        doc_len: list[int] = []

        for internal_id, book in enumerate(books):
            doc_ids.append(book.doc_id)
            terms = preprocess(document_text(book))
            doc_len.append(len(terms))
            # Positions are indices in the processed term stream (docs and
            # queries are processed identically, so positions are comparable).
            for pos, term in enumerate(terms):
                bucket = postings.setdefault(term, {})
                # Docs are added in ascending internal_id order, so appending a
                # new doc key keeps each postings dict sorted by doc id.
                bucket.setdefault(internal_id, []).append(pos)

        return cls(doc_ids, postings, doc_len)

    # -- accessors -----------------------------------------------------------

    @property
    def num_docs(self) -> int:
        return len(self.doc_ids)

    @property
    def avgdl(self) -> float:
        # Average document length for BM25 length normalization (Lecture 6).
        return self._total_len / len(self.doc_len) if self.doc_len else 0.0

    def df(self, term: str) -> int:
        # Document frequency: number of docs containing the term (slide: df/term).
        return len(self.postings.get(term, {}))

    def tf(self, term: str, internal_id: int) -> int:
        # tf comes straight from the positional postings length.
        return len(self.postings.get(term, {}).get(internal_id, ()))

    def doc_ids_for(self, term: str) -> list[int]:
        """Sorted internal doc ids that contain `term` — the postings list a
        Boolean merge consumes. Sorted by construction; no re-sorting needed."""
        return list(self.postings.get(term, {}).keys())

    def external_id(self, internal_id: int) -> str:
        return self.doc_ids[internal_id]

    def internal_id(self, external_id: str) -> int | None:
        return self._ext2int.get(external_id)

    # -- persistence (§6: persist so startup is fast) ------------------------

    def save(self, path: Path = INDEX_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(
                {"doc_ids": self.doc_ids,
                 "postings": self.postings,
                 "doc_len": self.doc_len},
                fh, protocol=pickle.HIGHEST_PROTOCOL,
            )

    @classmethod
    def load(cls, path: Path = INDEX_PATH) -> "InvertedIndex":
        with path.open("rb") as fh:
            state = pickle.load(fh)   # our own artifact only (§6)
        return cls(state["doc_ids"], state["postings"], state["doc_len"])


def document_text(book) -> str:
    """The text we index for a book. Per §5 this is the (merged) description;
    isolated here so folding in title/subjects later is a one-line change."""
    return book.description


if __name__ == "__main__":
    import time

    from ..ingest.merge import read_corpus

    books = read_corpus()
    t0 = time.monotonic()
    index = InvertedIndex.from_corpus(books)
    build_s = time.monotonic() - t0
    print(f"built index over {index.num_docs} docs in {build_s:.1f}s")
    print(f"  vocabulary: {len(index.postings)} terms")
    print(f"  avgdl: {index.avgdl:.1f} tokens")
    print(f"  df('hunger')={index.df('hunger')}  df('dystopia')={index.df('dystopia')}")

    index.save()
    reloaded = InvertedIndex.load()
    assert reloaded.postings == index.postings
    assert reloaded.doc_ids == index.doc_ids
    size_mb = INDEX_PATH.stat().st_size / 1e6
    print(f"  persisted + reloaded OK ({size_mb:.1f} MB at {INDEX_PATH.name})")
