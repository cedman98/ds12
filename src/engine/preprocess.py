"""Turn raw text into index terms — the ONE preprocessing pipeline.

CLAUDE.md §6: the *same* function must be applied to documents and to queries so
the two share an identical vocabulary. That is the whole point of exposing a
single `preprocess()` entry point: if a query term and a document term describe
the same word, they must reduce to the same string, or retrieval silently fails.

This module is distinct from ingest/normalize.py: that one canonicalizes record
*identifiers* (title/author/ISBN) for merge-time matching; this one turns
document *text* into terms for the index, and runs on every description and every
query (they must never import each other).

Pipeline, each step named to its IR concept:
    1. Unicode normalization (NFKD) + case folding  — collapse é/e, upper/lower
    2. Tokenization (our own regex)                 — split into word tokens
    3. Stopword removal                             — drop high-frequency, low-
                                                       information function words
    4. Porter stemming                              — morphological normalization,
                                                       e.g. stabbed/stabbing -> stab
"""

import re
import unicodedata

from nltk.stem import PorterStemmer

# An explicit, in-repo English stopword list (visible, not a black box — §2.2).
# Classic IR function-word list; extend deliberately if the corpus needs it.
STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "isn't", "it", "its",
    "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not",
    "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
    "ourselves", "out", "over", "own", "s", "same", "she", "should", "shouldn't",
    "so", "some", "such", "t", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "were",
    "weren't", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "won't", "would", "wouldn't", "you", "your", "yours",
    "yourself", "yourselves",
})

# Module-level stemmer: the Porter algorithm is pure/stateless, so this is a
# shared read-only tool, not hidden mutable state (§10).
_STEMMER = PorterStemmer()

# Tokens are maximal runs of ASCII letters/digits; everything else (punctuation,
# whitespace) is a separator. Runs after fold(), so input is already lowercased.
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def fold(text: str) -> str:
    """Unicode-normalize (NFKD, strip accents) and case-fold. 'Café' -> 'cafe'."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return text.lower()


def tokenize(text: str) -> list[str]:
    """Fold, then split into word tokens. Punctuation is dropped as separators."""
    return _TOKEN_RE.findall(fold(text))


def preprocess(
    text: str,
    *,
    remove_stopwords: bool = True,
    stem: bool = True,
) -> list[str]:
    """Full pipeline: raw text -> ordered list of index terms.

    Order is preserved so callers (e.g. the positional index) can assign term
    positions by enumeration. The flags exist for teaching/inspection — the
    engine always calls it with the defaults, identically for docs and queries.
    """
    terms = tokenize(text)
    if remove_stopwords:
        terms = [t for t in terms if t not in STOPWORDS]
    if stem:
        terms = [_STEMMER.stem(t) for t in terms]
    return terms
