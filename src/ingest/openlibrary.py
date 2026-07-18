"""Source B: a polite, cached, rate-limited Open Library API client.

Open Library is free and needs no key. We use it to enrich Goodreads records
with `subjects`, `first_publish_year`, `number_of_pages_median`, and an
independent `description` (CLAUDE.md §5). This module is *transport only*:
fetching, caching, rate-limiting, and thin parsing of the response shape. The
decision of whether a returned edition actually matches our book — and with what
confidence — lives in matching.py, orchestrated by merge.py (§4).

Politeness contract (§5):
  * a real User-Agent carrying a contact email,
  * >= ~1 second between network calls,
  * every response cached on disk keyed by the exact request, so a re-run never
    re-hits the network for something already fetched.
"""

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "raw" / "openlibrary_cache"

SEARCH_URL = "https://openlibrary.org/search.json"
# Only the fields we actually use, so responses stay small and cacheable.
SEARCH_FIELDS = (
    "key,title,author_name,first_publish_year,"
    "number_of_pages_median,subject,isbn,language,edition_count"
)

# A real, contactable User-Agent per Open Library's fair-use policy (§5).
USER_AGENT = "DS12-BookSearch/0.1 (contact: cedms98@gmail.com)"


class OpenLibraryClient:
    """Cached, rate-limited HTTP access to Open Library.

    State (session, last-request clock, cache dir) is held on the instance
    rather than in module globals, so the rate limiter has no hidden state
    (§10).
    """

    def __init__(
        self,
        cache_dir: Path = CACHE_DIR,
        min_interval_s: float = 1.0,
        timeout_s: float = 20.0,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_s = min_interval_s
        self.timeout_s = timeout_s
        self._last_request_ts: float | None = None
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": USER_AGENT})
        # Observability for the demo: how often the cache saved us a request.
        self.hits = 0
        self.misses = 0

    # -- cache ---------------------------------------------------------------

    def _cache_path(self, url: str) -> Path:
        # Key on the fully-rendered request URL; identical logical requests hash
        # to the same file regardless of dict ordering (params are sorted).
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, path: Path) -> dict | None:
        if not path.exists():
            return None
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)["data"]

    def _write_cache(self, path: Path, url: str, data: dict) -> None:
        # Self-documenting envelope: keeps the source URL + fetch time next to
        # the payload so the caching story is inspectable during the demo.
        envelope = {
            "url": url,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "data": data,
        }
        with path.open("w", encoding="utf-8") as fh:
            json.dump(envelope, fh, ensure_ascii=False, indent=2)

    # -- transport -----------------------------------------------------------

    def _throttle(self) -> None:
        # Sleep only enough to keep >= min_interval between *network* calls.
        if self._last_request_ts is not None:
            elapsed = time.monotonic() - self._last_request_ts
            wait = self.min_interval_s - elapsed
            if wait > 0:
                time.sleep(wait)
        self._last_request_ts = time.monotonic()

    def _get(self, base_url: str, params: dict | None = None) -> dict:
        # Build a canonical URL (sorted params) so the cache key is stable.
        url = base_url
        if params:
            url = f"{base_url}?{urlencode(sorted(params.items()))}"

        path = self._cache_path(url)
        cached = self._read_cache(path)
        if cached is not None:
            self.hits += 1
            return cached  # cache hit: no network, no sleep (§5)

        self.misses += 1
        self._throttle()
        for attempt in range(3):
            resp = self._session.get(url, timeout=self.timeout_s)
            if resp.status_code == 429:  # rate limited: back off and retry
                time.sleep(self.min_interval_s * (attempt + 2))
                continue
            if resp.status_code == 404:
                data: dict = {}  # cache the miss so we don't refetch it
                self._write_cache(path, url, data)
                return data
            resp.raise_for_status()
            data = resp.json()
            self._write_cache(path, url, data)
            return data
        raise requests.HTTPError(f"Open Library kept rate-limiting: {url}")

    # -- public API ----------------------------------------------------------

    def search(
        self,
        title: str,
        author: str | None = None,
        isbn: str | None = None,
        limit: int = 5,
    ) -> list[dict]:
        """Return up to `limit` candidate docs from the Search API. Raw shape;
        matching.py decides which (if any) is really our book."""
        params: dict[str, str | int] = {
            "title": title,
            "fields": SEARCH_FIELDS,
            "limit": limit,
        }
        if author:
            params["author"] = author
        if isbn:
            params["isbn"] = isbn
        return self._get(SEARCH_URL, params).get("docs", [])

    def get_work(self, work_key: str) -> dict:
        """Fetch a Work record (holds the long `description` and canonical
        `subjects`). `work_key` looks like '/works/OL12345W'."""
        key = work_key if work_key.startswith("/works/") else f"/works/{work_key}"
        return self._get(f"https://openlibrary.org{key}.json")


# -- thin parsers (response shape only, no matching logic) -------------------


def parse_search_doc(doc: dict) -> dict:
    """Pull the enrichment fields we care about out of a Search API doc."""
    return {
        "work_key": doc.get("key"),                       # '/works/OL...W'
        "title": doc.get("title", ""),
        "author_names": doc.get("author_name", []),
        "first_publish_year": doc.get("first_publish_year"),
        "number_of_pages_median": doc.get("number_of_pages_median"),
        "subjects": doc.get("subject", []) or [],
        "isbns": doc.get("isbn", []) or [],
        "languages": doc.get("language", []) or [],
        "edition_count": doc.get("edition_count", 0),
    }


def parse_work_description(work: dict) -> str:
    """Open Library descriptions are either a plain string or a
    {'type': ..., 'value': ...} typed-text object. Flatten to text."""
    desc = work.get("description")
    if isinstance(desc, dict):
        return str(desc.get("value", "")).strip()
    if isinstance(desc, str):
        return desc.strip()
    return ""


if __name__ == "__main__":
    # Smoke test against a known book; a second run should be all cache hits.
    client = OpenLibraryClient()
    docs = client.search("The Hunger Games", author="Suzanne Collins", limit=3)
    print(f"search returned {len(docs)} candidates "
          f"(hits={client.hits} misses={client.misses})")
    if docs:
        top = parse_search_doc(docs[0])
        print(f"  top: {top['title']!r} year={top['first_publish_year']} "
              f"pages={top['number_of_pages_median']} "
              f"subjects={len(top['subjects'])} work={top['work_key']}")
        if top["work_key"]:
            work = client.get_work(top["work_key"])
            desc = parse_work_description(work)
            print(f"  description: {desc[:120]!r}...")
    print(f"final cache stats: hits={client.hits} misses={client.misses}")
