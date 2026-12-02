"""
Pipeline orchestrator: plan -> search -> select -> fetch -> ingest -> synthesize.

Replaces the ReAct agent loop entirely. The measured evidence for this design:
- The legacy loop cost 5-9 LLM calls and minutes of serial scraping to do what
  amounted to URL selection — badly (bot-walled picks, redundant queries).
- gpt-oss fallback models are tool-calling native and STRUCTURALLY cannot emit
  the text-ReAct format (verified: 400 tool_use_failed). On the free tier,
  plan-and-execute is the only architecture every chain member can drive.
- Cost per run: exactly 2 LLM calls (plan + synthesis) instead of 5-9.

`on_event` is an optional async callback receiving (stage, data) tuples —
wired to real streaming in M3; the pipeline is already truthful about its
progress because each stage boundary is a real event.
"""
import asyncio
import logging
import time

from chains.report_chain import get_report_generation_chain, assemble_report
from rag.vector_store import create_ephemeral_vector_store, ingest_sources
from .cache import get_cached_scrape, store_scrape
from .fetch import Fetcher
from .planner import plan_queries
from .search import search_queries, select_urls

logger = logging.getLogger("research-agent")

# Oversampling factor: fetch more URLs than max_sources because some fraction
# always fails (bot walls, timeouts, thin content). Deterministic rank order
# means the best-ranked survivors win.
FETCH_OVERSAMPLE = 2


async def _noop_event(stage: str, data: dict) -> None:
    pass


async def run_research_pipeline(topic: str, max_sources: int, on_event=None) -> dict:
    """
    Executes the full research pipeline. Returns a dict with the report and
    run metadata. Raises ValueError with a user-safe message when no usable
    sources can be gathered.
    """
    emit = on_event or _noop_event
    t0 = time.monotonic()

    # 1. Plan — one small structured call; degrades to [topic] on any failure
    await emit("planning", {"topic": topic})
    queries = await plan_queries(topic)

    # 2. Search — all sub-queries in parallel across the engine chain
    await emit("searching", {"queries": queries})
    results = await search_queries(queries, max_results_per_query=5)
    if not results:
        raise ValueError(
            "Web search returned no results for this topic. Try rephrasing it."
        )

    # 3. Select — deterministic, domain-diverse, oversampled for fetch failures
    candidate_urls = select_urls(results, max_urls=max_sources * FETCH_OVERSAMPLE)

    # 4. Fetch — bounded parallel, SSRF-validated, trafilatura extraction.
    # Scrape cache: URLs extracted within the TTL skip the network entirely.
    await emit("fetching", {"url_count": len(candidate_urls)})
    cached_hits: dict[str, dict] = {}
    to_fetch: list[str] = []
    for url in candidate_urls:
        hit = get_cached_scrape(url)
        if hit and len(hit.get("text", "")) >= 500:
            cached_hits[url] = {
                "url": url, "final_url": url,
                "text": hit["text"], "title": hit.get("title") or "",
            }
        else:
            to_fetch.append(url)

    fetcher = Fetcher()
    freshly_fetched = await fetcher.fetch_many(to_fetch) if to_fetch else []
    for item in freshly_fetched:
        store_scrape(item["url"], item["text"], item.get("title") or "")

    fresh_by_url = {item["url"]: item for item in freshly_fetched}
    extracted = [
        cached_hits.get(url) or fresh_by_url.get(url)
        for url in candidate_urls
    ]
    extracted = [e for e in extracted if e is not None]
    if cached_hits:
        logger.info("scrape cache: %d/%d URLs served from cache", len(cached_hits), len(candidate_urls))

    # Best-ranked survivors up to max_sources, input order preserved
    sources = extracted[:max_sources]
    if not sources:
        raise ValueError(
            "Could not extract usable content from any source. "
            "The pages may be bot-protected or unavailable — try a different topic."
        )
    await emit("fetched", {
        "kept": len(sources),
        "fetched": len(extracted),
        "titles": [s.get("title") or s["url"] for s in sources],
    })

    # 5. Ingest — ephemeral in-memory store, deduped chunks.
    # Embedding is sync + rate-paced — keep it off the event loop.
    await emit("ingesting", {"source_count": len(sources)})
    store, client = create_ephemeral_vector_store("run")
    try:
        chunks = await asyncio.to_thread(ingest_sources, store, sources)

        # 6. Synthesize — retrieval + report generation (async LCEL),
        # then the verification pass assembles the final report: citations
        # validated, source list built from real metadata, never the LLM.
        await emit("synthesizing", {})
        chain = get_report_generation_chain(store, chunks)
        draft = await chain.ainvoke(topic)
        report = assemble_report(
            draft, topic,
            [{"url": s["url"], "title": s.get("title") or ""} for s in sources],
        )
    finally:
        # Ephemeral client memory is reclaimed on GC; deleting the collection
        # releases it deterministically instead of at the collector's leisure.
        try:
            client.delete_collection("run")
        except Exception:
            pass

    elapsed = time.monotonic() - t0
    await emit("complete", {"elapsed_seconds": round(elapsed, 1)})
    logger.info("pipeline complete in %.1fs — %d sources, topic %r", elapsed, len(sources), topic)

    return {
        "report": report,
        "sources_meta": [
            {"url": s["url"], "title": s.get("title") or "", "final_url": s.get("final_url", s["url"])}
            for s in sources
        ],
        "queries": queries,
        "elapsed_seconds": round(elapsed, 1),
    }
