"""Decide whether an Open Library candidate is really the same book as a
Goodreads record, and how confident we are.

This is deliberately separate from openlibrary.py (transport) and normalize.py
(key canonicalization). It consumes the match keys normalize.py produces and
applies an ordered set of tiers, strongest first:

    1. isbn          exact ISBN-13 agreement                -> authoritative
    2. title_author  identical normalized title + shared author surname
    3. fuzzy         high title-token overlap (author boosts confidence)
    4. none          below the acceptance threshold -> not merged

Confidence is a plain, explainable number in [0, 1]; merge.py records the tier
and confidence per book so the merge report is auditable (CLAUDE.md §5).
"""

from dataclasses import dataclass

from .normalize import author_surname, norm_title, to_isbn13

ACCEPT_THRESHOLD = 0.60   # below this we treat the candidate as "no match"


@dataclass
class MatchResult:
    matched: bool
    tier: str            # "isbn" | "title_author" | "fuzzy" | "none"
    confidence: float
    doc: dict | None     # the parsed search doc that won, or None
    reason: str


def _title_tokens(title: str) -> set[str]:
    return set(norm_title(title).split())


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _surnames(*author_fields: str) -> set[str]:
    # Authors can be a comma-separated string ("A, B") or a list of names;
    # take each contributor's surname so multi-author books still match.
    surnames: set[str] = set()
    for field in author_fields:
        for part in field.split(","):
            s = author_surname(part)
            if s:
                surnames.add(s)
    return surnames


def verify_candidate(book, doc: dict) -> MatchResult:
    """Score one parsed Open Library search doc against a Goodreads Book."""
    # Tier 1 — ISBN: authoritative when both sides carry a valid, equal ISBN-13.
    if book.isbn13:
        cand_isbns = {to_isbn13(i) for i in doc.get("isbns", [])}
        cand_isbns.discard(None)
        if book.isbn13 in cand_isbns:
            return MatchResult(True, "isbn", 0.98, doc, f"isbn13={book.isbn13}")

    gr_tokens = _title_tokens(book.title)
    ol_tokens = _title_tokens(doc.get("title", ""))
    jac = _jaccard(gr_tokens, ol_tokens)

    gr_surnames = _surnames(book.author)
    ol_surnames = _surnames(*doc.get("author_names", []))
    author_agree = bool(gr_surnames & ol_surnames)

    # Tier 2 — identical title AND a shared author surname.
    if jac == 1.0 and author_agree:
        return MatchResult(True, "title_author", 0.90, doc, "title+author exact")

    # Tier 3 — fuzzy: strong title overlap; author agreement raises confidence.
    if jac >= 0.70:
        conf = 0.50 + 0.35 * jac + (0.10 if author_agree else 0.0)
        conf = min(conf, 0.89)  # keep strictly below the title_author tier
        if conf >= ACCEPT_THRESHOLD:
            reason = f"title_jaccard={jac:.2f} author_agree={author_agree}"
            return MatchResult(True, "fuzzy", round(conf, 3), doc, reason)

    return MatchResult(False, "none", 0.0, None, f"title_jaccard={jac:.2f}")


def best_match(book, docs: list[dict]) -> MatchResult:
    """Pick the highest-confidence accepted candidate. Ties break toward the
    doc with more editions (a proxy for the canonical work)."""
    best = MatchResult(False, "none", 0.0, None, "no candidates")
    for doc in docs:
        result = verify_candidate(book, doc)
        if not result.matched:
            continue
        if result.confidence > best.confidence or (
            result.confidence == best.confidence
            and result.doc is not None
            and doc.get("edition_count", 0) > (best.doc or {}).get("edition_count", 0)
        ):
            best = result
    return best
