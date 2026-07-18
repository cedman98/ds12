# Bookr — a book search engine & genre classifier

A from-scratch information-retrieval prototype for the DS12 *Text Mining and
Information Retrieval* final (XU Exponential University). It ingests book data
from **two independent sources**, builds a **hand-written** inverted index and
retrieval stack (Boolean, VSM, BM25, plus static-quality net scoring and
champion lists), predicts genres with a **scikit-learn** multi-label classifier,
evaluates everything against hand-built relevance judgments, and serves it all
through a FastAPI web app with a (proudly) mid-2000s **Web 2.0** UI.

The retrieval core is implemented from the lecture formulas — **no
`TfidfVectorizer`, `rank_bm25`, `whoosh`, `gensim`, or embeddings**. Every
formula carries a comment naming its lecture source.

---

## Exam requirements → where they live

| Requirement | Where |
|---|---|
| Text from **>1 source**, merged | `src/ingest/` — Goodreads CSV + Open Library API → `merge.py` |
| **Preprocessing** (tokenize, normalize, stopwords, stem) | `src/engine/preprocess.py` |
| **Representation & analysis** (vector space, similarity, classification) | `src/engine/`, `src/model/` |
| **Retrieval: Boolean / VSM / BM25** (all three, switchable) | `boolean.py`, `vsm.py`, `bm25.py` |
| **Evaluation** (Precision/Recall, MAP) | `src/engine/evaluate.py`, `data/qrels/` |
| **Web prototype** (FastAPI) | `main.py`, `src/api/` |

---

## Architecture

```mermaid
flowchart LR
  GR["Goodreads CSV"] --> MG["merge + reconcile"]
  OL["Open Library API<br/>(cached, rate-limited)"] --> MG
  MG --> CORP[("corpus.parquet")]

  CORP --> PRE["preprocess<br/>tokenize · NFKD · stopwords · Porter stem"]
  PRE --> IDX[("positional inverted index")]

  IDX --> BOOL[Boolean AND/OR/NOT]
  IDX --> VSM["VSM — tf-idf ltc + cosine"]
  IDX --> BM25["BM25 (k1, b)"]
  IDX --> NET["g(d) net score + champion lists"]

  CORP --> CLF["TF-IDF → NB / LogReg / LinearSVM"]
  IDX --> EVAL["evaluate: P@k, R@k, MAP"]

  BOOL --> API["FastAPI: /search, /ui/search"]
  VSM --> API
  BM25 --> API
  NET --> API
  CLF --> API2["/predict-genres, /ui/predict"]
```

Pipeline direction: **ingest → preprocess → index → retrieve / classify →
evaluate → serve.**

```
main.py                     FastAPI entrypoint; lifespan builds the whole engine
src/
  ingest/                   two sources → one reconciled corpus
    schema.py               canonical Book record
    normalize.py            identifier match keys (title/author/ISBN)
    goodreads.py            Source A: CSV loader
    openlibrary.py          Source B: cached, rate-limited API client
    matching.py             tiered candidate verification + confidence
    merge.py                orchestrate tiers, reconcile fields, persist + report
  engine/                   the hand-written IR core (NO search libraries)
    preprocess.py           the one shared doc/query pipeline
    index.py                positional inverted index + persistence
    boolean.py              sorted-list merge (AND/OR/NOT)
    vsm.py                  tf-idf (ltc) + cosine
    bm25.py                 BM25, configurable k1/b
    quality.py              static quality g(d), net score, champion lists
    evaluate.py             P@k, R@k, MAP over qrels
  model/                    genre classification (scikit-learn allowed here)
    fit.py                  trains NB/LogReg/SVM, writes artifacts + results.json
    predict.py              loads artifacts, predicts genres
  api/                      web layer
    service.py              framework-agnostic search/predict orchestration
    endpoints.py            JSON: /search, /predict-genres
    pages.py                HTML UI: /ui/search, /ui/predict
    models.py               Pydantic request/response models
    templates/              Jinja2 (Web 2.0 styling)
tests/                      63 unit tests
data/qrels/                 committed relevance judgments + eval report
```

---

## Data sources

**A — Goodreads "Best Books Ever" CSV** (Kaggle). ~52k books; we keep the
51,089 with a usable description. Genres come as an *ordered* shelf list
(position = rank; the dataset has no vote counts).

**B — Open Library REST API.** A polite, cached, rate-limited client (real
`User-Agent` + contact email, ~1 req/s, every response cached under
`data/raw/openlibrary_cache/` so re-runs never re-hit the network). Enriches the
top-N most-rated books with `subjects`, `first_publish_year`, page counts, and
an independent description. `merge.py` matches the two sources in tiers
(ISBN → title+author → fuzzy) and reconciles them into one corpus. The
enrichment subset size is a knob (default 300; bump it for a full overnight run,
which reuses the cache).

> `data/raw/` and `data/processed/` are gitignored; regenerate them via the
> pipeline below.

---

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                     # install deps

# 1. build the corpus (needs a Kaggle token at ~/.kaggle/access_token)
uv run python -m src.ingest.goodreads       # download CSV → data/raw/
uv run python -m src.ingest.merge --limit 300   # merge + enrich → corpus.parquet

# 2. build the index and train the classifier
uv run python -m src.engine.index           # positional inverted index → index.pkl
uv run python -m src.model.fit              # train NB/LogReg/SVM → artifacts/

# 3. run it
uv run uvicorn main:app --reload            # http://127.0.0.1:8000/ui/search

# evaluation + tests
uv run python -m src.engine.evaluate        # P@k, R@k, MAP table
uv run pytest -q                            # 63 tests
```

---

## Retrieval models

All four are switchable in the UI and via `GET /search?method=...`.

- **Boolean** — `AND` / `OR` / `NOT` (+ parentheses) evaluated by a **two-pointer
  merge over sorted postings** (IIR "INTERSECT"), not Python sets. Unranked; we
  present the matching set best-quality-first via `g(d)`.
- **VSM** — SMART **`ltc`** weighting: `(1 + log10 tf) · log10(N/df)`,
  cosine-normalized. Document norms are precomputed for fast scoring.
- **BM25** — `Σ IDF(t) · f(t,D)(k1+1) / (f(t,D) + k1(1 − b + b·|D|/avgdl))`,
  defaults `k1=1.5, b=0.75`, both tunable live.
- **Net score + champion lists** — static quality
  `g(d) = norm(log(1+rating_count)) · norm(average_rating)`, ranked by
  `net(q,d) = g(d) + cos(q,d)`. Per-term **champion lists** (top-K by
  `g(d)·tf-idf`) give a ~15× speedup with no loss on the top results (toggle in
  the UI).

### VSM acceptance test (mandatory)
`tests/test_vsm.py` reproduces the Lecture-5 "Frodo" worked example: it verifies
the engine's `idf(orc)=0`, `idf(Frodo)=idf(stab)=0.176`, reproduces the slide's
cosines `d1=1.00 / d2=0.95 / d3=0.00` via the lecture's method, and confirms the
engine's own full-document ranking order. (The engine uses full-document
normalization — correct for ranking real books of different lengths — which is
why its absolute cosines differ from the slide's query-term-only simplification.)

---

## Genre classification

Multi-label prediction of a book's genres from its **description**. Restricted to
the **top-12 genres** (Goodreads format tags `Audiobook`/`Novels` removed).
TF-IDF features (sklearn), three One-vs-Rest models, stratified split, fixed
seed. Full report in `src/model/artifacts/results.json`.

| Model | micro-F1 | macro-F1 |
|---|---|---|
| **Logistic Regression** | **0.727** | **0.694** |
| Linear SVM | 0.711 | 0.672 |
| Naive Bayes | 0.673 | 0.540 |

*(44,907 examples; 36k train / 9k test.)* Per-class F1 ranges from **0.86**
(Fiction) down to **0.52** (Adult, an audience tag that overlaps everything).

> **We do not report accuracy.** On imbalanced multi-label data it is
> misleading (predicting no labels scores deceptively well). Micro-F1 (overall)
> and macro-F1 (treats rare genres equally) are the honest metrics.

---

## Evaluation

Retrieval is scored against **hand-built qrels** (`data/qrels/qrels.json`) over
10 known-item / series queries. Relevance is judged from **title + author**
metadata (e.g. Rowling + "harry potter" → 16 books), while retrieval runs over
**description text** — independent signals, so the test is fair. Numbers from
`data/qrels/eval_report.json`:

| Method | P@10 | R@10 | MAP |
|---|---|---|---|
| Boolean | 0.25 | 0.32 | 0.30 |
| VSM (ltc) | 0.38 | 0.48 | 0.42 |
| BM25 | 0.44 | 0.55 | 0.49 |
| **Net (g(d)+cos)** | **0.50** | **0.65** | **0.68** |

The ordering matches IR theory: Boolean (unranked) is weakest; VSM improves;
BM25's length normalization + saturation improve further; and static-quality net
scoring wins, because these queries target famous, heavily-rated books that
`g(d)` promotes.

---

## Design rules

- The graded IR core (`src/engine/`) is **hand-written from lecture formulas** —
  no `TfidfVectorizer`, `rank_bm25`, `whoosh`, `elasticsearch`, `gensim`, or
  embeddings. Every formula cites its slide.
- **scikit-learn is used only in `src/model/`** (the classification task).
- `ingest/normalize.py` (canonicalizes *identifiers* for record matching) and
  `engine/preprocess.py` (turns *document text* into index terms) are separate
  modules and never import each other.
- Pure functions in `engine/`; the same `preprocess()` runs on documents and
  queries so their vocabularies can never drift.

## Testing

```bash
uv run pytest -q      # 63 tests: preprocess, index, boolean, vsm (Frodo),
                      # bm25, quality, model prep, api, evaluation metrics
```
