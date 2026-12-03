"""
Web search with corrected ddgs engine chain and deterministic result selection.

Corrections vs the legacy implementation:
- "bing" is not a valid ddgs 9.x text engine (verified live: the library warns
  "backends do not exist" and silently falls to auto) — removed.
- Engine fallback chain: duckduckgo -> yahoo -> brave -> auto, per plan.
- Multiple sub-queries run in parallel (ddgs is sync — via threads).
- Selection is deterministic and domain-diverse: round-robin across domains
  so one dominant domain (e.g. wikipedia) can't crowd out primary sources.
"""
import asyncio
import logging
from urllib.parse import urlparse, urlunparse, parse_qs, urlencode

import httpx
from ddgs import DDGS

from config import settings

logger = logging.getLogger("research-agent")

ENGINE_CHAIN = ("duckduckgo", "yahoo", "brave", "auto")

# Tracking parameters stripped during URL normalization — they break
# deduplication (same page, different campaign junk) and carry no content.
TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "gclid", "fbclid", "ref", "source",
}


def normalize_url(url: str) -> str:
    """Canonical form for dedupe: lowercase host, no fragment, no tracking params."""
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if not host:
            return url
        port = f":{parsed.port}" if parsed.port else ""
        query = parse_qs(parsed.query, keep_blank_values=False)
        query = {k: v for k, v in query.items() if k.lower() not in TRACKING_PARAMS}
        clean_query = urlencode(query, doseq=True)
        path = parsed.path or "/"
        return urlunparse((parsed.scheme.lower(), host + port, path, "", clean_query, ""))
    except Exception:
        return url


def search_tavily(query: str, max_results: int = 5) -> list[dict]:
    """
    Tavily Search API — the datacenter-safe primary engine.

    ddgs scraping is soft/hard-blocked by search engines from cloud IPs
    (measured on Render: duckduckgo empty, brave 405/429, 13s+ connect
    timeouts — the search phase alone consumed 52s of a 65s run). Tavily is
    a real API built for server-side use: ~1s per query, no IP reputation
    problem. Free tier: 1,000 credits/month hard-capped (no card, billing
    impossible), basic search costs 1 credit. Quota exhaustion or any
    failure falls through to the scraping chain — degraded, never dead.

    Returns raw dicts in ddgs shape so downstream normalization is shared.
    """
    resp = httpx.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {settings.TAVILY_API_KEY}"},
        json={"query": query, "max_results": max_results, "search_depth": "basic"},
        timeout=12,
    )
    resp.raise_for_status()
    return [
        {"title": r.get("title") or "", "href": r.get("url") or "", "body": r.get("content") or ""}
        for r in resp.json().get("results", [])
    ]


def search_one_query(query: str, max_results: int = 5) -> list[dict]:
    """
    Searches one query through the engine fallback chain.
    Returns normalized [{title, url, snippet}] — possibly empty.
    Synchronous (ddgs is sync) — parallelize with asyncio.to_thread.
    """
    results = []
    if settings.TAVILY_API_KEY:
        try:
            results = search_tavily(query, max_results)
            if results:
                logger.info("search for %r succeeded via tavily api", query)
        except Exception as exc:
            logger.info("tavily api failed for %r: %s — scraping fallback", query, str(exc)[:120])
    for engine in ENGINE_CHAIN:
        if results:
            break
        try:
            with DDGS(timeout=15) as ddgs:
                results = list(ddgs.text(query, max_results=max_results, backend=engine))
            if results:
                if engine != ENGINE_CHAIN[0]:
                    logger.info("search for %r succeeded on fallback engine '%s'", query, engine)
                break
        except Exception as exc:
            logger.info("search engine '%s' failed for %r: %s", engine, query, str(exc)[:100])

    normalized = []
    for r in results:
        url = r.get("href") or r.get("url")
        if not url:
            continue
        normalized.append({
            "title": str(r.get("title") or url),
            "url": str(url),
            "snippet": str(r.get("body") or r.get("snippet") or ""),
        })
    return normalized


async def search_queries(queries: list[str], max_results_per_query: int = 5) -> list[dict]:
    """
    Runs all sub-queries in parallel. Returns results tagged with their query
    and position for deterministic downstream selection:
    [{title, url, snippet, query, rank}] — rank is position within its query.
    """
    per_query = await asyncio.gather(
        *(asyncio.to_thread(search_one_query, q, max_results_per_query) for q in queries)
    )
    tagged = []
    for query, results in zip(queries, per_query):
        for rank, r in enumerate(results):
            tagged.append({**r, "query": query, "rank": rank})
    logger.info(
        "search complete: %d queries yielded %d raw results",
        len(queries), len(tagged),
    )
    return tagged


def select_urls(results: list[dict], max_urls: int) -> list[str]:
    """
    Deterministic domain-diverse selection.

    Round-robin across domains by best rank: each domain contributes its best
    unselected result per round, so no single domain crowds out others.
    Dedupe is by normalized URL.
    """
    best_per_url: dict[str, dict] = {}
    for r in results:
        key = normalize_url(r["url"])
        if key not in best_per_url or r["rank"] < best_per_url[key]["rank"]:
            best_per_url[key] = r

    by_domain: dict[str, list[dict]] = {}
    for key, r in best_per_url.items():
        domain = (urlparse(r["url"]).hostname or "").lower().removeprefix("www.")
        by_domain.setdefault(domain, []).append(r)
    for domain_results in by_domain.values():
        domain_results.sort(key=lambda r: r["rank"])

    # Flatten rounds into one ordering: (round, rank, original position).
    # Round-robin across domains is preserved (round 0 = every domain's best),
    # but WITHIN a round, entries order by result rank — not alphabetical
    # domain name. This matters every time slots truncate mid-round (production
    # evidence: 17 domains, 10 slots): previously the winners were chosen by
    # alphabet, so a strong zzz.com hit lost to a weak aaa.com hit.
    order_index = {id(r): i for i, r in enumerate(results)}
    flat: list[tuple] = []
    for entries in by_domain.values():
        for rd, r in enumerate(entries):
            flat.append((rd, r["rank"], order_index.get(id(r), 0), r["url"]))
    flat.sort(key=lambda t: (t[0], t[1], t[2]))

    selected: list[str] = [url for *_, url in flat[:max_urls]]

    logger.info(
        "selection: %d unique candidates -> %d selected across %d domains",
        len(best_per_url), len(selected), len(by_domain),
    )
    return selected
