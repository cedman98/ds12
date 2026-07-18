"""Vector Space Model — tf-idf (ltc) with cosine similarity (CLAUDE.md §6, Lec 5).

Weighting is the SMART "ltc" scheme, applied to both documents and the query:
    l — log term frequency:   1 + log10(tf)            (slide 69)
    t — inverse doc frequency: log10(N / df)           (slide 71)
    c — cosine normalization:  divide by the vector's Euclidean length (slide 74)

Score is the true cosine between the query vector and each *full* document
vector:
    cos(q, d) = (Σ_t w(t,q)·w(t,d)) / (‖q‖ · ‖d‖)

Document norms ‖d‖ are precomputed once so per-query scoring only walks the
postings of the query terms (Manning's cosine-score algorithm). Note that a term
occurring in every document has idf = 0, so under ltc it drops out of both the
scores and the norms — which is exactly why idf(orc)=0 makes 'orc' irrelevant in
the Frodo example.

(Reproducing the *exact* slide cosines 1.00/0.95/0.00 needs the lecture's
simplified normalization over query terms only; that controlled computation lives
in tests/test_vsm.py. This engine uses full-document normalization, which is the
correct choice for ranking real books of very different lengths.)
"""

import math
from collections import Counter, defaultdict

from .index import InvertedIndex
from .preprocess import preprocess


def tf_weight(tf: int) -> float:
    # l: logarithmic term frequency, 1 + log10(tf) for tf > 0 (slide 69).
    return 1.0 + math.log10(tf) if tf > 0 else 0.0


class VSM:
    def __init__(self, index: InvertedIndex) -> None:
        self.index = index
        self._idf_cache: dict[str, float] = {}
        self.doc_norm = self._compute_doc_norms()

    def idf(self, term: str) -> float:
        # t: inverse document frequency, log10(N/df) (slide 71). A term in every
        # doc has df=N -> idf=0. Unknown terms (df=0) contribute nothing.
        if term not in self._idf_cache:
            df = self.index.df(term)
            self._idf_cache[term] = math.log10(self.index.num_docs / df) if df else 0.0
        return self._idf_cache[term]

    def _compute_doc_norms(self) -> list[float]:
        # ‖d‖ = sqrt(Σ_t w(t,d)^2) over every term in d, computed once (slide 74).
        sq = [0.0] * self.index.num_docs
        for term, postings in self.index.postings.items():
            idf = self.idf(term)
            if idf == 0.0:
                continue  # zero-weight terms cannot affect the norm
            for doc, positions in postings.items():
                w = tf_weight(len(positions)) * idf
                sq[doc] += w * w
        return [math.sqrt(x) for x in sq]

    def score(
        self,
        query: str,
        k: int | None = 10,
        candidates: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Rank documents by cosine similarity to `query`. Returns
        (internal_doc_id, score) descending; ties broken by doc id.

        If `candidates` is given, only those docs are scored — this is the hook
        champion lists use to restrict scoring to a promising subset."""
        q_terms = preprocess(query)                      # SAME pipeline as docs
        if not q_terms:
            return []

        # Query weights (ltc) and ‖q‖.
        q_weights: dict[str, float] = {}
        for term, qtf in Counter(q_terms).items():
            idf = self.idf(term)
            w = tf_weight(qtf) * idf
            if w != 0.0:
                q_weights[term] = w
        q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
        if q_norm == 0.0:
            return []

        # Accumulate dot products, walking only the query terms' postings.
        dots: dict[int, float] = defaultdict(float)
        for term, wq in q_weights.items():
            idf = self.idf(term)
            for doc, positions in self.index.postings.get(term, {}).items():
                if candidates is not None and doc not in candidates:
                    continue
                dots[doc] += wq * tf_weight(len(positions)) * idf

        ranked: list[tuple[int, float]] = []
        for doc, dot in dots.items():
            dn = self.doc_norm[doc]
            if dn > 0.0:
                ranked.append((doc, dot / (q_norm * dn)))
        ranked.sort(key=lambda pair: (-pair[1], pair[0]))
        return ranked if k is None else ranked[:k]


if __name__ == "__main__":
    from ..ingest.merge import read_corpus

    books = read_corpus()
    index = InvertedIndex.load()
    vsm = VSM(index)
    for q in ["dystopian survival", "wizard school magic", "detective murder mystery"]:
        print(f"\nquery: {q!r}")
        for doc, s in vsm.score(q, k=5):
            print(f"  {s:.3f}  {books[doc].title}")
