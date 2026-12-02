"""
Bounded-parallel asynchronous page fetching and content extraction.

Design notes:
- Global semaphore caps total concurrent fetches (default 6); a per-host
  semaphore (default 2) prevents hammering any single site — both politeness
  and anti-bot-trigger avoidance.
- Extraction is trafilatura-first: it strips boilerplate (nav, ads, footers,
  cookie walls), preserves document structure, and yields REAL metadata
  (title, date) — the old bs4 approach returned page text including all
  boilerplate and discarded titles entirely. BeautifulSoup is the fallback
  when trafilatura finds nothing.
- All network access goes through pipeline.ssrf.safe_fetch.
"""
import asyncio
import logging
from collections import defaultdict
from urllib.parse import urlparse

import httpx
import trafilatura
from bs4 import BeautifulSoup
from trafilatura import extract_metadata

from config import settings

from .ssrf import SSRFError, safe_fetch

logger = logging.getLogger("research-agent")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

MIN_EXTRACTED_TEXT_LENGTH = 500  # uniform quality gate — applied to EVERY source


def extract_content(html: str) -> tuple[str, str | None]:
    """
    Extracts (text, title) from HTML. trafilatura first, BeautifulSoup fallback.

    Returns ("", None) when nothing usable is found — callers apply the
    length gate.
    """
    text = ""
    title = None

    try:
        meta = extract_metadata(html)
        if meta and meta.title:
            title = meta.title.strip() or None
    except Exception:
        pass  # metadata is best-effort; never fatal

    try:
        text = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            favor_recall=True,
        ) or ""
    except Exception as exc:
        logger.info("trafilatura extraction failed: %s", exc)

    if len(text) < MIN_EXTRACTED_TEXT_LENGTH:
        # BeautifulSoup fallback — strip boilerplate tags manually
        try:
            soup = BeautifulSoup(html, "lxml")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
                tag.decompose()
            fallback_text = " ".join(t.strip() for t in soup.stripped_strings)
            if len(fallback_text) > len(text):
                text = fallback_text
            if not title and soup.title and soup.title.string:
                title = soup.title.string.strip() or None
        except Exception as exc:
            logger.info("bs4 fallback extraction failed: %s", exc)

    return text, title


class Fetcher:
    """
    Bounded-parallel fetcher. One instance per research run (cheap to create;
    the httpx client is shared process-wide via factory).
    """

    def __init__(self, max_concurrent: int = 6, per_host: int = 2,
                 max_bytes: int = 2 * 1024 * 1024, timeout: float = 20.0):
        self._global_sem = asyncio.Semaphore(max_concurrent)
        self._host_sems: dict[str, asyncio.Semaphore] = defaultdict(
            lambda: asyncio.Semaphore(per_host)
        )
        self._max_bytes = max_bytes
        self._timeout = timeout

    async def fetch_one(self, client: httpx.AsyncClient, url: str) -> dict | None:
        """
        Fetches and extracts one URL. Returns a source dict on success:
        {url, final_url, text, title} — or None on ANY failure (network,
        validation, extraction). Failures are logged, never fatal: partial
        source sets are the normal case on the messy real web.
        """
        host = urlparse(url).hostname or ""
        try:
            async with self._global_sem:
                async with self._host_sems[host]:
                    final_url, body, _ctype = await safe_fetch(
                        client, url,
                        max_bytes=self._max_bytes,
                        headers={"User-Agent": USER_AGENT,
                                 "Accept": "text/html,application/xhtml+xml"},
                    )
        except SSRFError as exc:
            logger.info("fetch blocked for %s: %s", url, exc)
            return None
        except (httpx.HTTPError, asyncio.TimeoutError) as exc:
            logger.info("fetch failed for %s: %s", url, str(exc)[:120])
            return None
        except Exception as exc:
            logger.info("unexpected fetch error for %s: %s", url, str(exc)[:120])
            return None

        # Extraction is CPU-bound — off the event loop
        html = body.decode("utf-8", errors="replace")
        text, title = await asyncio.to_thread(extract_content, html)

        if len(text) < MIN_EXTRACTED_TEXT_LENGTH:
            logger.info("fetch quality gate dropped %s (%d chars)", url, len(text))
            return None

        if len(text) > settings.EXTRACTION_TEXT_CAP:
            # cut at the last whitespace inside the cap — no mid-word truncation
            text = text[:settings.EXTRACTION_TEXT_CAP].rsplit(None, 1)[0]

        return {
            "url": url,
            "final_url": final_url,
            "text": text,
            "title": title or "",
        }

    async def fetch_many(self, urls: list[str]) -> list[dict]:
        """
        Fetches all URLs bounded-parallel. Returns successful extractions
        in input-url order (order matters — it carries search ranking).
        """
        timeout = httpx.Timeout(self._timeout, connect=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            results = await asyncio.gather(
                *(self.fetch_one(client, u) for u in urls),
                return_exceptions=False,
            )
        succeeded = [r for r in results if r is not None]
        logger.info(
            "fetch complete: %d/%d URLs yielded usable content",
            len(succeeded), len(urls),
        )
        return succeeded
