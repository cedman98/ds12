"""Canonicalize *identifiers* (title, author, ISBN) into stable match keys.

This module exists purely to decide whether two records from different sources
refer to the same book. It runs once, at merge time. It is NOT the document-text
pipeline: see engine/preprocess.py for that. Per CLAUDE.md, these two modules do
different jobs and must never import each other.
"""

import re
import unicodedata


def norm_title(t: str) -> str:
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    t = t.lower()
    t = re.sub(r"\((.*?)\)", "", t)          # drop "(Discworld, #3)"
    t = re.sub(r"[:;].*$", "", t)            # drop subtitle after colon
    t = re.sub(r"^(the|a|an)\s+", "", t)
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return " ".join(t.split())


def norm_author(a: str) -> str:
    a = unicodedata.normalize("NFKD", a).encode("ascii", "ignore").decode().lower()
    a = re.sub(r"\(.*?\)", "", a)            # "(Goodreads Author)"
    a = re.sub(r"[^a-z ]", " ", a)
    return " ".join(a.split())


def author_surname(a: str) -> str:
    parts = norm_author(a).split()
    return parts[-1] if parts else ""


def primary_author(raw: str) -> str:
    """The first-listed author, with role tags dropped, case preserved — a clean
    query name for the Open Library search. Goodreads packs co-contributors and
    tags into one field ('Jane Austen, Anna Quindlen (Introduction)'), which the
    API's author filter rejects wholesale."""
    first = raw.split(",")[0]                 # drop co-authors/illustrators
    first = re.sub(r"\(.*?\)", "", first)     # drop "(Goodreads Author)" etc.
    return " ".join(first.split())


def _isbn13_check_digit(first12: str) -> int:
    # ISBN-13 check digit: weights alternate 1,3,1,3,... over the first 12 digits.
    s = sum((1 if i % 2 == 0 else 3) * int(c) for i, c in enumerate(first12))
    return (10 - s % 10) % 10


def to_isbn13(raw: str | None) -> str | None:
    """Return a *valid* ISBN-13, or None. Invalid check digits are rejected so
    sentinel/junk values (e.g. Goodreads' '9999999999999' missing marker) can
    never become a false match key shared across unrelated books.
    """
    if not raw:
        return None
    d = re.sub(r"[^0-9Xx]", "", str(raw))
    if len(d) == 13 and d.isdigit():
        # Accept only if the check digit is internally consistent.
        return d if int(d[12]) == _isbn13_check_digit(d[:12]) else None
    if len(d) == 10:
        core = "978" + d[:9]
        return core + str(_isbn13_check_digit(core))
    return None
