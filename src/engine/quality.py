"""Static quality g(d), net scoring, and champion lists (CLAUDE.md §6, Lec 5).

This is the project's differentiator. Two ideas from the lecture:

1. Static (query-independent) quality — how "good" a document is regardless of
   the query, from its Goodreads reception:

       g(d) = normalized(log(1 + rating_count)) · normalized(average_rating)

   Each factor is min-max normalized across the corpus into [0, 1], so g(d) ∈
   [0, 1]. (Min-max is invariant to the log base, so log10 vs ln is immaterial.)
   Documents are then ranked by the NET score combining relevance and quality:

       net(q, d) = g(d) + cos(q, d)                     (Lec 5, "net score")

2. Champion lists (a.k.a. fancy/top lists) — a SPEED optimization (Lec 5 /
   IIR 7.1.3). For each term we precompute the top-K documents by g(d)·tf-idf(t,d).
   At query time we score only the union of the query terms' champion lists;
   if that yields too few hits we fall back to the full postings. This trades a
   little recall for a lot of speed, which the UI toggle lets us demo live.
"""

import heapq
import math

from .index import InvertedIndex
from .preprocess import preprocess
from .vsm import VSM, tf_weight


def _minmax(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    span = hi - lo
    if span == 0.0:
        return [0.0] * len(values)          # degenerate: no discrimination
    return [(v - lo) / span for v in values]


class Quality:
    def __init__(self, vsm: VSM, books, champion_k: int = 50) -> None:
        self.vsm = vsm
        self.index: InvertedIndex = vsm.index
        self.champion_k = champion_k
        self.g = self._compute_g(books)
        self.champions = self._build_champions()

    # -- static quality g(d) -------------------------------------------------

    def _compute_g(self, books) -> list[float]:
        by_id = {b.doc_id: b for b in books}
        log_rc, avg_rating = [], []
        for i in range(self.index.num_docs):
            b = by_id[self.index.external_id(i)]
            log_rc.append(math.log10(1 + max(b.rating_count, 0)))   # log(1+rc)
            avg_rating.append(float(b.average_rating))
        norm_rc = _minmax(log_rc)
        norm_ar = _minmax(avg_rating)
        return [rc * ar for rc, ar in zip(norm_rc, norm_ar)]

    # -- champion lists (speed: precompute top-K per term) -------------------

    def _build_champions(self) -> dict[str, list[int]]:
        champions: dict[str, list[int]] = {}
        for term, postings in self.index.postings.items():
            idf = self.vsm.idf(term)
            # top-K by g(d)·tf-idf(t,d); nlargest avoids a full sort per term.
            champions[term] = heapq.nlargest(
                self.champion_k,
                postings,
                key=lambda doc, p=postings, i=idf: self.g[doc] * tf_weight(len(p[doc])) * i,
            )
        return champions

    # -- scoring -------------------------------------------------------------

    def net_score(
        self,
        query: str,
        k: int | None = 10,
        use_champions: bool = False,
    ) -> list[tuple[int, float]]:
        """Rank by net(q,d) = g(d) + cos(q,d). With `use_champions`, score only
        the query terms' champion lists, falling back to full postings when the
        champion set yields fewer than k hits (§6 speed/quality toggle)."""
        candidates: set[int] | None = None
        if use_champions:
            candidates = set()
            for term in set(preprocess(query)):
                candidates.update(self.champions.get(term, ()))

        cos = self.vsm.score(query, k=None, candidates=candidates)
        if use_champions and (k is not None and len(cos) < k):
            cos = self.vsm.score(query, k=None)     # fall back to full postings

        net = [(doc, self.g[doc] + score) for doc, score in cos]
        net.sort(key=lambda pair: (-pair[1], pair[0]))
        return net if k is None else net[:k]


if __name__ == "__main__":
    from ..ingest.merge import read_corpus

    books = read_corpus()
    index = InvertedIndex.load()
    vsm = VSM(index)
    quality = Quality(vsm, books)
    by_id = {b.doc_id: b for b in books}

    q = "wizard school magic"
    print(f"query: {q!r}\n")
    print("  -- pure cosine (VSM) --")
    for doc, s in vsm.score(q, k=5):
        print(f"    cos={s:.3f} g={quality.g[doc]:.3f}  {books[doc].title}")
    print("\n  -- net score g(d)+cos (quality-boosted) --")
    for doc, s in quality.net_score(q, k=5):
        b = by_id[index.external_id(doc)]
        print(f"    net={s:.3f} ({b.rating_count} ratings, {b.average_rating})  {b.title}")
