"""Boolean retrieval — AND / OR / NOT over the inverted index (CLAUDE.md §6).

The graded idea here is the *merge algorithm*: postings are sorted lists of
doc ids, and set operations are done by walking those lists with pointers (IIR
Fig. 1.6 "INTERSECT"), NOT by dumping them into Python sets. Keeping the lists
sorted end-to-end is what makes this linear and composable.

A tiny recursive-descent evaluator turns a query string into these merges:

    expr   := or
    or     := and ( 'OR' and )*
    and    := not ( ['AND'] not )*          # adjacency means AND (implicit)
    not    := 'NOT' not | atom
    atom   := '(' expr ')' | TERM

Precedence is NOT > AND > OR. Every TERM is pushed through the shared
preprocess() pipeline first, so a query word matches the same stemmed term the
index stored (§6).
"""

import re

from .index import InvertedIndex
from .preprocess import preprocess

# ---------------------------------------------------------------------------
# Merge primitives: each walks two ASCENDING, duplicate-free id lists once.
# ---------------------------------------------------------------------------

def intersect(a: list[int], b: list[int]) -> list[int]:
    """AND — ids present in both (IIR INTERSECT: advance the smaller pointer)."""
    out: list[int] = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out


def union(a: list[int], b: list[int]) -> list[int]:
    """OR — ids in either, still sorted, emitting the smaller head each step."""
    out: list[int] = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out


def difference(a: list[int], b: list[int]) -> list[int]:
    """a AND NOT b — the efficient form of NOT under an AND (no complement)."""
    out: list[int] = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        elif a[i] < b[j]:
            out.append(a[i])
            i += 1
        else:
            j += 1
    out.extend(a[i:])
    return out


def complement(a: list[int], num_docs: int) -> list[int]:
    """NOT a — every doc id in [0, num_docs) that is absent from `a`."""
    out: list[int] = []
    j = 0
    for x in range(num_docs):
        if j < len(a) and a[j] == x:
            j += 1
        else:
            out.append(x)
    return out


# ---------------------------------------------------------------------------
# Query evaluator
# ---------------------------------------------------------------------------

# A token is a parenthesis or a maximal run of non-space, non-paren characters.
_TOKEN_RE = re.compile(r"\(|\)|[^()\s]+")


class _Parser:
    def __init__(self, index: InvertedIndex, tokens: list[str]) -> None:
        self.index = index
        self.tokens = tokens
        self.pos = 0

    # -- token stream helpers --
    def _peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _peek_upper(self) -> str | None:
        tok = self._peek()
        return tok.upper() if tok is not None else None

    def _next(self) -> str:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    # -- grammar --
    def parse(self) -> list[int]:
        node = self._or()
        if self.pos != len(self.tokens):
            raise ValueError(f"unexpected token: {self._peek()!r}")
        return node

    def _or(self) -> list[int]:
        node = self._and()
        while self._peek_upper() == "OR":
            self._next()
            node = union(node, self._and())
        return node

    def _and(self) -> list[int]:
        node = self._not()
        # Continue while another atom follows — explicit 'AND' or mere adjacency.
        while (up := self._peek_upper()) is not None and up not in ("OR", ")"):
            if up == "AND":
                self._next()
            node = intersect(node, self._not())
        return node

    def _not(self) -> list[int]:
        if self._peek_upper() == "NOT":
            self._next()
            return complement(self._not(), self.index.num_docs)
        return self._atom()

    def _atom(self) -> list[int]:
        if self._peek() is None:
            raise ValueError("unexpected end of query")
        tok = self._next()
        if tok == "(":
            node = self._or()
            if self._peek() != ")":
                raise ValueError("unbalanced parentheses: missing ')'")
            self._next()
            return node
        if tok == ")":
            raise ValueError("unbalanced parentheses: unexpected ')'")
        return self._term_postings(tok)

    def _term_postings(self, word: str) -> list[int]:
        # Same preprocessing as documents. A word may stem to several tokens
        # (rare); require all of them (AND). A stopword stems to nothing and so
        # matches no document.
        toks = preprocess(word)
        if not toks:
            return []
        result = self.index.doc_ids_for(toks[0])
        for t in toks[1:]:
            result = intersect(result, self.index.doc_ids_for(t))
        return result


def search_boolean(index: InvertedIndex, query: str) -> list[int]:
    """Evaluate a Boolean query to a sorted list of internal doc ids.

    Boolean retrieval is unranked by definition; results are returned in doc-id
    order. Ranking is the job of VSM / BM25 / static quality g(d).
    """
    tokens = _TOKEN_RE.findall(query)
    if not tokens:
        return []
    return _Parser(index, tokens).parse()
