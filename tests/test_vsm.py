"""VSM acceptance test — the mandatory Frodo example (CLAUDE.md §6, Lec 5 s.60-67).

Three things are checked:
  1. The engine's idf values match the slide exactly (scheme-independent).
  2. The slide's cosine scores 1.00 / 0.95 / 0.00 are reproduced using the
     LECTURE's method (raw tf, vectors normalized over the query terms only).
  3. The engine's own ranking (full-document ltc cosine) puts the docs in the
     right ORDER — its absolute scores differ from the slide because it
     normalizes over the whole document, which is correct for real ranking.
"""

import math
from collections import Counter
from types import SimpleNamespace

from src.engine.index import InvertedIndex
from src.engine.preprocess import preprocess
from src.engine.vsm import VSM

QUERY = "Frodo stabs orc"
FRODO_DOCS = [
    SimpleNamespace(doc_id="d1", description="Frodo accidentally stabbed Sam and then some orcs"),
    SimpleNamespace(doc_id="d2", description="Frodo was stabbing regular orcs but never stabbed super orcs"),
    SimpleNamespace(doc_id="d3", description="Sam was having a barbecue with some friendly orcs"),
]


def idx():
    return InvertedIndex.from_corpus(FRODO_DOCS)


# --- 1. idf values (these are what the slide reports) ----------------------

def test_engine_idf_matches_slide():
    vsm = VSM(idx())
    assert vsm.idf("orc") == 0.0                       # df=3=N  -> log10(1)=0
    assert math.isclose(vsm.idf("frodo"), 0.176, abs_tol=1e-3)
    assert math.isclose(vsm.idf("stab"), 0.176, abs_tol=1e-3)


# --- 2. reproduce the slide's cosines via the lecture's method -------------

def _slide_cosine(doc_terms, query_terms, df, n):
    """The lecture's worked example: weight = raw_tf * log10(N/df), and the
    document vector is normalized over the QUERY terms only."""
    def idf(t):
        return math.log10(n / df[t]) if df.get(t) else 0.0

    def vec(terms):
        c = Counter(terms)
        return {t: c[t] * idf(t) for t in query_terms}  # query-term subspace

    q = vec(query_terms)
    d = vec(doc_terms)
    dot = sum(q[t] * d[t] for t in query_terms)
    nq = math.sqrt(sum(v * v for v in q.values()))
    nd = math.sqrt(sum(v * v for v in d.values()))
    return dot / (nq * nd) if nq and nd else 0.0


def test_slide_cosine_scores_reproduced():
    processed = {b.doc_id: preprocess(b.description) for b in FRODO_DOCS}
    q_terms = preprocess(QUERY)
    n = len(FRODO_DOCS)
    df = Counter()
    for terms in processed.values():
        df.update(set(terms))

    scores = {doc: _slide_cosine(terms, q_terms, df, n)
              for doc, terms in processed.items()}
    assert math.isclose(scores["d1"], 1.00, abs_tol=0.01)
    assert math.isclose(scores["d2"], 0.95, abs_tol=0.01)
    assert math.isclose(scores["d3"], 0.00, abs_tol=0.01)


# --- 3. the engine ranks the docs in the correct order ---------------------

def test_engine_ranking_order():
    vsm = VSM(idx())
    index = vsm.index
    results = vsm.score(QUERY, k=None)
    ranked_docs = [index.external_id(doc) for doc, _ in results]

    # d3 shares only 'orc' (idf 0), so it scores 0 and is not retrieved.
    assert "d3" not in ranked_docs
    assert ranked_docs[:2] == ["d1", "d2"]          # d1 ahead of d2
    assert results[0][1] > results[1][1] > 0.0
