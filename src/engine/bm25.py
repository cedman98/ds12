"""BM25 ranking (CLAUDE.md §6, Lecture 6 — Manning IIR eq. 11.32).

    BM25(D, Q) = Σ_{t∈Q} IDF(t) · [ f(t,D)·(k1+1) ]
                                   ─────────────────────────────────────
                                   [ f(t,D) + k1·(1 - b + b·|D|/avgdl) ]

Reading the knobs:
    k1  term-frequency saturation. k1=0 ignores tf entirely (idf-only); larger
        k1 lets repeated terms keep mattering.
    b   length normalization, in [0,1]. b=0 ignores document length; b=1 fully
        normalizes by |D|/avgdl.

IDF(t) = log10(N/df) matches the idf we use for VSM (Lec 5 s.71), so a term in
every document contributes nothing. Defaults k1=1.5, b=0.75; both are overridable
per query so the presentation can show each knob's effect live.
"""

import math
from collections import defaultdict

from .index import InvertedIndex
from .preprocess import preprocess


class BM25:
    def __init__(self, index: InvertedIndex, k1: float = 1.5, b: float = 0.75) -> None:
        self.index = index
        self.k1 = k1
        self.b = b
        self._idf_cache: dict[str, float] = {}

    def idf(self, term: str) -> float:
        # log10(N/df); df=N -> 0, unknown term -> 0 (Lec 5 s.71, as in VSM).
        if term not in self._idf_cache:
            df = self.index.df(term)
            self._idf_cache[term] = math.log10(self.index.num_docs / df) if df else 0.0
        return self._idf_cache[term]

    def score(
        self,
        query: str,
        k: int | None = 10,
        k1: float | None = None,
        b: float | None = None,
    ) -> list[tuple[int, float]]:
        """Rank documents by BM25. `k1`/`b` override the instance defaults for
        this call only — that is the live-demo hook the API exposes."""
        k1 = self.k1 if k1 is None else k1
        b = self.b if b is None else b
        avgdl = self.index.avgdl or 1.0

        # Sum over the distinct query terms (the formula carries no query-tf).
        q_terms = set(preprocess(query))
        scores: dict[int, float] = defaultdict(float)
        for term in q_terms:
            idf = self.idf(term)
            if idf == 0.0:
                continue
            for doc, positions in self.index.postings.get(term, {}).items():
                f = len(positions)                       # f(t, D)
                dl = self.index.doc_len[doc]             # |D|
                denom = f + k1 * (1.0 - b + b * dl / avgdl)
                scores[doc] += idf * (f * (k1 + 1.0)) / denom

        ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
        return ranked if k is None else ranked[:k]


if __name__ == "__main__":
    from ..ingest.merge import read_corpus

    books = read_corpus()
    index = InvertedIndex.load()
    bm25 = BM25(index)
    q = "dystopian survival"
    print(f"query: {q!r}")
    for label, kw in [("defaults k1=1.5 b=0.75", {}),
                      ("b=0 (no length norm)", {"b": 0.0}),
                      ("k1=0 (ignore tf)", {"k1": 0.0})]:
        print(f"\n  -- {label} --")
        for doc, s in bm25.score(q, k=3, **kw):
            print(f"    {s:.3f}  {books[doc].title}")
