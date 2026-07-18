"""Retrieval evaluation: Precision@k, Recall@k, MAP over qrels (CLAUDE.md §2.5, §6).

Methodology (documented so the judgments are defensible, not rigged):
  * Queries are known-item / series lookups with an OBJECTIVE relevant set —
    the books by a specific author whose title marks them as part of that work
    (see QUERY_RULES). Relevance is judged from title + author metadata.
  * Retrieval, by contrast, runs over the DESCRIPTION text. So the relevance
    oracle and the ranking signal are independent: this measures whether
    description-based retrieval can find the right books.
  * The qrels file (data/qrels/qrels.json) is regenerated from these rules, so
    it is reproducible and auditable rather than hand-typed doc ids.

The metrics themselves are implemented from their definitions (this is an IR
course); sklearn is not used here.
"""

import json
from pathlib import Path

from ..ingest.merge import read_corpus
from .boolean import search_boolean

REPO_ROOT = Path(__file__).resolve().parents[2]
QRELS_PATH = REPO_ROOT / "data" / "qrels" / "qrels.json"

METHODS = ("boolean", "vsm", "bm25", "net")
AP_CUTOFF = 100          # rank depth used for Average Precision
DEFAULT_K = 10           # cutoff for P@k / R@k


# -- relevance rules (the "hand-built" judgments, as reproducible predicates) --

def _title_has(book, *words) -> bool:
    t = book.title.lower()
    return any(w in t for w in words)


QUERY_RULES = {
    "harry potter wizard school":
        lambda b: "rowling" in b.author.lower() and "harry potter" in b.title.lower(),
    "lord of the rings hobbit":
        lambda b: "tolkien" in b.author.lower() and _title_has(
            b, "lord of the rings", "hobbit", "fellowship", "two towers",
            "return of the king", "silmarillion"),
    "hunger games dystopia survival":
        lambda b: "collins" in b.author.lower() and _title_has(
            b, "hunger games", "catching fire", "mockingjay"),
    "pride and prejudice":
        lambda b: "austen" in b.author.lower() and "pride and prejudice" in b.title.lower(),
    "sherlock holmes detective":
        lambda b: "doyle" in b.author.lower() and _title_has(b, "holmes", "sherlock"),
    "narnia lion witch wardrobe":
        lambda b: "lewis" in b.author.lower() and _title_has(
            b, "narnia", "lion", "caspian", "dawn treader", "silver chair",
            "last battle", "magician's nephew", "horse and his boy"),
    "dune arrakis":
        lambda b: "herbert" in b.author.lower() and "dune" in b.title.lower(),
    "twilight vampire romance":
        lambda b: "meyer" in b.author.lower() and _title_has(
            b, "twilight", "new moon", "eclipse", "breaking dawn"),
    "great gatsby":
        lambda b: "fitzgerald" in b.author.lower() and "gatsby" in b.title.lower(),
    "1984 orwell dystopia":
        lambda b: "orwell" in b.author.lower() and ("1984" in b.title or "nineteen eighty" in b.title.lower()),
}


def build_qrels(books, path: Path = QRELS_PATH) -> dict:
    """Materialize the relevance rules into a committed qrels file."""
    queries = {}
    for query, rule in QUERY_RULES.items():
        relevant = sorted(b.doc_id for b in books if rule(b))
        queries[query] = {"query": query, "relevant": relevant}
    qrels = {
        "_methodology": "Relevance = books by the named author whose title marks "
                        "them as part of the work (title+author oracle). Retrieval "
                        "runs over descriptions — an independent signal.",
        "queries": queries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(qrels, fh, indent=2)
    return qrels


def load_qrels(path: Path = QRELS_PATH) -> dict:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


# -- metrics (from definitions) ---------------------------------------------

def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k == 0:
        return 0.0
    return sum(1 for d in retrieved[:k] if d in relevant) / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for d in retrieved[:k] if d in relevant) / len(relevant)


def average_precision(retrieved: list[str], relevant: set[str]) -> float:
    # AP = mean of P@rank at each rank holding a relevant doc, /|relevant| so
    # relevant docs never retrieved contribute 0 (recall-aware).
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


# -- running the evaluation --------------------------------------------------

def _ranked_doc_ids(method, query, index, vsm, bm25, quality, cutoff) -> list[str]:
    if method == "boolean":
        ids = search_boolean(index, query)
        ids.sort(key=lambda i: quality.g[i], reverse=True)
        internal = ids[:cutoff]
    elif method == "vsm":
        internal = [i for i, _ in vsm.score(query, k=cutoff)]
    elif method == "bm25":
        internal = [i for i, _ in bm25.score(query, k=cutoff)]
    elif method == "net":
        internal = [i for i, _ in quality.net_score(query, k=cutoff)]
    else:
        raise ValueError(method)
    return [index.external_id(i) for i in internal]


def run_evaluation(index, vsm, bm25, quality, qrels, k=DEFAULT_K) -> dict:
    report = {}
    for method in METHODS:
        p_sum = r_sum = ap_sum = 0.0
        per_query = {}
        for query, entry in qrels["queries"].items():
            relevant = set(entry["relevant"])
            ranked = _ranked_doc_ids(method, query, index, vsm, bm25, quality, AP_CUTOFF)
            p = precision_at_k(ranked, relevant, k)
            r = recall_at_k(ranked, relevant, k)
            ap = average_precision(ranked, relevant)
            per_query[query] = {f"P@{k}": round(p, 4), f"R@{k}": round(r, 4),
                                "AP": round(ap, 4), "n_relevant": len(relevant)}
            p_sum += p
            r_sum += r
            ap_sum += ap
        n = len(qrels["queries"])
        report[method] = {
            f"P@{k}": round(p_sum / n, 4),
            f"R@{k}": round(r_sum / n, 4),
            "MAP": round(ap_sum / n, 4),
            "per_query": per_query,
        }
    return report


if __name__ == "__main__":
    from .bm25 import BM25
    from .index import InvertedIndex
    from .quality import Quality
    from .vsm import VSM

    books = read_corpus()
    build_qrels(books)                    # regenerate committed qrels
    qrels = load_qrels()
    index = InvertedIndex.load()
    vsm = VSM(index)
    quality = Quality(vsm, books)
    report = run_evaluation(index, vsm, BM25(index), quality, qrels)

    print(f"Evaluated {len(qrels['queries'])} queries "
          f"(P@{DEFAULT_K}, R@{DEFAULT_K}, MAP@{AP_CUTOFF})\n")
    print(f"{'method':10}{'P@10':>9}{'R@10':>9}{'MAP':>9}")
    for method in METHODS:
        m = report[method]
        print(f"{method:10}{m['P@10']:>9}{m['R@10']:>9}{m['MAP']:>9}")

    out = REPO_ROOT / "data" / "qrels" / "eval_report.json"
    with out.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nwrote {out.relative_to(REPO_ROOT)}")
