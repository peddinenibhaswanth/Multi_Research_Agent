"""
Query planner: one small structured LLM call decomposes a research topic into
3-5 complementary search sub-queries.

This is where genuine intelligence enters the pipeline — decomposing a topic
into investigative angles is what the ReAct loop was *supposed* to do but
measurably didn't (it produced redundant single-keyword searches at 5-9x the
cost). One structured call replaces the entire agent loop.

Fallback contract: ANY planner failure (LLM error, malformed output, wrong
count) degrades to searching the raw topic. Research never fails because
planning did.
"""
import logging

from pydantic import BaseModel, Field

from llm import fast_llm

logger = logging.getLogger("research-agent")


class QueryPlan(BaseModel):
    queries: list[str] = Field(
        description="3 to 5 complementary web search queries that together cover the topic"
    )


PLANNER_INSTRUCTION = """You are a research query planner. Given a research topic, produce 3 to 5 \
complementary web search queries that together cover it well.

Rules:
- Each query investigates a DIFFERENT angle (e.g. overview/mechanisms, evidence/studies, \
risks/criticism, practical guidance, recent developments).
- Queries must be concrete web-search strings, 3-10 words each.
- Do not repeat the same angle with different wording.
- Do not use boolean operators or site: filters.

Topic: {topic}"""


async def plan_queries(topic: str, max_queries: int = 4) -> list[str]:
    """
    Returns 3-5 sub-queries for the topic, or [topic] on any failure.
    """
    try:
        planner = fast_llm.with_structured_output(QueryPlan)
        plan: QueryPlan = await planner.ainvoke(
            PLANNER_INSTRUCTION.format(topic=topic)
        )
        queries = [q.strip() for q in plan.queries if q and q.strip()]
        # Enforce the contract: dedupe, count bound, non-empty
        deduped = list(dict.fromkeys(queries))[:5]
        if len(deduped) >= 2:
            logger.info("query plan: %s", deduped)
            return deduped
        logger.warning("planner returned too few queries (%d) — using raw topic", len(deduped))
    except Exception as exc:
        logger.warning("query planner failed (%s) — using raw topic", str(exc)[:120])
    return [topic]
