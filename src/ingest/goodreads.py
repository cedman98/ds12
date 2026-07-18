"""Source A: the Goodreads "Best Books Ever" CSV -> canonical Book records.

Column names were verified against the real header (CLAUDE.md §5, §11 — never
assume). This dataset ships an *ordered* `genres` list (no vote counts) rather
than the vote-weighted string §5 anticipated; we keep list order as the ranking.
"""

import ast
import re
import shutil
from pathlib import Path

import pandas as pd

from .normalize import to_isbn13
from .schema import Book

KAGGLE_DATASET = "thedevastator/comprehensive-overview-of-52478-goodreads-best-b"
KAGGLE_CSV_NAME = "books_1.Best_Books_Ever.csv"

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = REPO_ROOT / "data" / "raw" / "goodreads.csv"

# Goodreads marks a missing ISBN with this all-nines sentinel; to_isbn13 also
# rejects it on the check digit, but we short-circuit obvious junk early.
ISBN_SENTINEL = "9999999999999"


def download_goodreads(dest: Path = RAW_CSV) -> Path:
    """Fetch the CSV from Kaggle into data/raw/. One-time setup; the file is
    gitignored (§3). Requires a Kaggle token at ~/.kaggle/access_token.
    """
    import kagglehub  # local import: only needed for the one-time download

    cache_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    src = cache_dir / KAGGLE_CSV_NAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    return dest


def _to_float(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _to_int(v: str) -> int | None:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _parse_genres(v: str) -> list[str]:
    # The cell is a Python list literal, e.g. "['Fantasy', 'Young Adult']".
    if not v:
        return []
    try:
        parsed = ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return []
    return [str(g).strip() for g in parsed if str(g).strip()]


def _parse_year(*candidates: str) -> int | None:
    # Dates come as MM/DD/YY (e.g. '09/14/08'); some cells carry a full year.
    for c in candidates:
        if not c:
            continue
        m = re.search(r"\b(1[0-9]{3}|20[0-9]{2})\b", c)   # explicit 4-digit year
        if m:
            return int(m.group(1))
        m = re.search(r"\b\d{1,2}/\d{1,2}/(\d{2})\b", c)  # 2-digit year, pivot @30
        if m:
            yy = int(m.group(1))
            return 2000 + yy if yy <= 30 else 1900 + yy
    return None


def load_goodreads(
    path: Path = RAW_CSV,
    drop_empty_description: bool = True,
    limit: int | None = None,
) -> list[Book]:
    """Load the CSV and map each row to a canonical Book (subjects filled later
    by Open Library). Rows with no indexable description are dropped by default
    since the retrieval engine indexes `description`.
    """
    # dtype=str + keep_default_na=False: parse every field ourselves, so an
    # empty cell is "" (not NaN) and numeric coercion stays explicit.
    df = pd.read_csv(path, dtype=str, keep_default_na=False)

    books: list[Book] = []
    seen: set[str] = set()
    for row in df.itertuples(index=False):
        doc_id = row.bookId.strip()
        if not doc_id or doc_id in seen:
            continue                              # keep doc_ids unique
        description = row.description.strip()
        if drop_empty_description and not description:
            continue
        seen.add(doc_id)

        isbn = row.isbn.strip()
        books.append(
            Book(
                doc_id=doc_id,
                title=row.title.strip(),
                author=row.author.strip(),
                description=description,
                genres=_parse_genres(row.genres),
                subjects=[],                      # Open Library fills this
                average_rating=_to_float(row.rating),
                rating_count=_to_int(row.numRatings) or 0,
                num_pages=_to_int(row.pages),
                first_publish_year=_parse_year(row.firstPublishDate, row.publishDate),
                isbn13=None if isbn == ISBN_SENTINEL else to_isbn13(isbn),
                source_flags={
                    "goodreads": True,
                    "openlibrary": False,
                    "language": row.language.strip(),   # kept for later filtering
                },
            )
        )
        if limit is not None and len(books) >= limit:
            break
    return books


if __name__ == "__main__":
    if not RAW_CSV.exists():
        print(f"downloading dataset -> {RAW_CSV} ...")
        download_goodreads()
    books = load_goodreads()
    with_isbn = sum(1 for b in books if b.isbn13)
    with_genre = sum(1 for b in books if b.genres)
    print(f"loaded {len(books)} books")
    print(f"  with valid isbn13:   {with_isbn}")
    print(f"  with >=1 genre:      {with_genre}")
    print(f"  sample: {books[0].title!r} by {books[0].author!r}")
    print(f"          genres[:4]={books[0].genres[:4]} year={books[0].first_publish_year}")
