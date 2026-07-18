"""Merge the two sources into one corpus (CLAUDE.md §2.1, §5).

Pipeline:
    1. load every Goodreads book (Source A),
    2. pick the top-N most-popular as the enrichment subset (Open Library is
       rate-limited, so we cannot politely enrich all ~52k in one sitting; the
       subset size is a knob — bump it and re-run for the full overnight pass,
       reusing the cache),
    3. for each, search Open Library, verify the best candidate (matching.py),
       and on a match pull the work description,
    4. reconcile the fields into the canonical Book,
    5. persist the corpus (parquet) + a small sample + an auditable report.

Reconciliation policy (documented so the examiner can see the choices):
    * description  Goodreads is primary (always present, it is the indexed
                   field); an independent Open Library description is appended
                   when it adds text, giving the "merged text" of §5.
    * subjects     from Open Library only (Goodreads gives `genres`; the two
                   are different fields and both are kept).
    * year/pages/  gap-fill only: keep the Goodreads value, fall back to Open
      isbn13       Library when Goodreads is missing it.
    * ratings      Goodreads only (Open Library has none).
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .goodreads import load_goodreads
from .matching import best_match
from .normalize import primary_author, to_isbn13
from .openlibrary import OpenLibraryClient, parse_search_doc, parse_work_description
from .schema import Book

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SAMPLE_DIR = REPO_ROOT / "data" / "sample"
CORPUS_PATH = PROCESSED_DIR / "corpus.parquet"
REPORT_PATH = PROCESSED_DIR / "merge_report.json"
SAMPLE_PATH = SAMPLE_DIR / "corpus_sample.jsonl"

MAX_SUBJECTS = 40          # Open Library subject lists can run to hundreds
MAX_SUBJECT_LEN = 60       # drop shelf-noise like long bestseller-list blurbs


def _clean_subjects(subjects: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s in subjects:
        s = str(s).strip()
        key = s.lower()
        if not s or len(s) > MAX_SUBJECT_LEN or key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= MAX_SUBJECTS:
            break
    return out


def _reconcile_description(gr: str, ol: str) -> str:
    # Goodreads is the primary indexed text; append the independent Open Library
    # description only when it contributes something new (§5 "merged text").
    if ol and ol.lower() not in gr.lower():
        return f"{gr}\n\n{ol}".strip()
    return gr


def enrich_book(book: Book, client: OpenLibraryClient) -> str:
    """Search + verify + reconcile one book in place. Returns the match tier."""
    # Search by title + primary author only. The raw Goodreads author string
    # breaks OL's author filter, and ISBN-as-filter tanks recall when the ISBN
    # isn't in OL; ISBN stays a *verification* signal in matching.py instead.
    docs = [parse_search_doc(d)
            for d in client.search(book.title, author=primary_author(book.author))]
    result = best_match(book, docs)

    book.source_flags["searched"] = True
    book.source_flags["match_tier"] = result.tier
    book.source_flags["match_confidence"] = result.confidence

    if not result.matched or result.doc is None:
        book.source_flags["openlibrary"] = False
        return "none"

    doc = result.doc
    book.source_flags["openlibrary"] = True
    book.source_flags["ol_work_key"] = doc.get("work_key")

    book.subjects = _clean_subjects(doc.get("subjects", []))
    if book.first_publish_year is None and doc.get("first_publish_year"):
        book.first_publish_year = int(doc["first_publish_year"])
    if book.num_pages is None and doc.get("number_of_pages_median"):
        book.num_pages = int(doc["number_of_pages_median"])
    if book.isbn13 is None:
        for cand in doc.get("isbns", []):
            if (fixed := to_isbn13(cand)):
                book.isbn13 = fixed
                break

    # One extra (cached) call for the independent description.
    if doc.get("work_key"):
        ol_desc = parse_work_description(client.get_work(doc["work_key"]))
        book.description = _reconcile_description(book.description, ol_desc)

    return result.tier


def _books_to_frame(books: list[Book]) -> pd.DataFrame:
    rows = []
    for b in books:
        d = asdict(b)
        d["source_flags"] = json.dumps(d["source_flags"], ensure_ascii=False)
        rows.append(d)
    return pd.DataFrame(rows)


def _opt_int(v) -> int | None:
    # Parquet promotes nullable int columns to float64 (NaN for nulls); coerce
    # back to the schema's `int | None` so the engine sees clean types.
    return None if v is None or pd.isna(v) else int(v)


def _opt_str(v) -> str | None:
    return None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)


def read_corpus(path: Path = CORPUS_PATH) -> list[Book]:
    """Load the persisted corpus back into Book objects (for the engine)."""
    df = pd.read_parquet(path)
    books = []
    for row in df.to_dict(orient="records"):
        row["source_flags"] = json.loads(row["source_flags"])
        row["genres"] = list(row["genres"])
        row["subjects"] = list(row["subjects"])
        row["rating_count"] = int(row["rating_count"])
        row["average_rating"] = float(row["average_rating"])
        row["num_pages"] = _opt_int(row["num_pages"])
        row["first_publish_year"] = _opt_int(row["first_publish_year"])
        row["isbn13"] = _opt_str(row["isbn13"])
        books.append(Book(**row))
    return books


def merge(enrich_limit: int = 300, min_interval_s: float = 1.0,
          sample_size: int = 200) -> dict:
    t0 = time.monotonic()
    books = load_goodreads()

    # Enrichment subset: most-rated books first (popularity == coverage on OL).
    subset = sorted(books, key=lambda b: b.rating_count, reverse=True)[:enrich_limit]

    client = OpenLibraryClient(min_interval_s=min_interval_s)
    tiers: dict[str, int] = {"isbn": 0, "title_author": 0, "fuzzy": 0, "none": 0}
    for i, book in enumerate(subset, 1):
        tier = enrich_book(book, client)
        tiers[tier] += 1
        if i % 25 == 0 or i == len(subset):
            print(f"  enriched {i}/{len(subset)}  "
                  f"(hits={client.hits} misses={client.misses})")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    _books_to_frame(books).to_parquet(CORPUS_PATH, index=False)

    # A small, human-readable slice for reproducibility (§3): the enriched ones.
    with SAMPLE_PATH.open("w", encoding="utf-8") as fh:
        for b in subset[:sample_size]:
            d = asdict(b)
            d["description"] = d["description"][:500]  # keep the sample small
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    matched = sum(v for k, v in tiers.items() if k != "none")
    report = {
        "corpus_size": len(books),
        "enrich_attempted": len(subset),
        "enrich_matched": matched,
        "match_rate": round(matched / len(subset), 3) if subset else 0.0,
        "tiers": tiers,
        "cache_hits": client.hits,
        "cache_misses": client.misses,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    with REPORT_PATH.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Merge Goodreads + Open Library")
    ap.add_argument("--limit", type=int, default=300,
                    help="how many top books to enrich via Open Library")
    ap.add_argument("--min-interval", type=float, default=1.0,
                    help="seconds between Open Library network calls")
    ap.add_argument("--sample-size", type=int, default=200)
    args = ap.parse_args()

    report = merge(args.limit, args.min_interval, args.sample_size)
    print("\nmerge report:")
    print(json.dumps(report, indent=2))
    print(f"\nwrote {CORPUS_PATH.relative_to(REPO_ROOT)}, "
          f"{SAMPLE_PATH.relative_to(REPO_ROOT)}, "
          f"{REPORT_PATH.relative_to(REPO_ROOT)}")
