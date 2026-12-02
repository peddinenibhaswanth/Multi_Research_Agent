"""
Report chain with citation integrity.

The guarantee, precisely stated: **citations in the report can only reference
pages that were actually fetched.** This is provenance, not proof — the model
can still attach a source number to a claim that page doesn't support, but it
cannot invent sources, titles, or URLs, because:
1. The LLM output schema (ReportDraft) has no sources field at all.
2. Context headers carry only [N] indices mapped to real fetched pages.
3. The verification pass strips any [N] outside the fetched range and builds
   the final source list programmatically from real extraction metadata.

Context budgeting: retrieval is capped per-source and in total so the prompt
fits the tightest budget in the fallback chain (Groq free tier, 8000 TPM
combined — measured in planning: ~3500 input tokens target).
"""
import logging
import re

from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

from rag.retriever import get_retriever
from models.schemas import ResearchReport, ReportDraft, Source
from llm import synthesis_llm

logger = logging.getLogger("research-agent")

# ~4 chars/token conservative estimate; 14000 chars ≈ 3500 tokens — leaves
# room for template + 3000 output tokens inside Groq's 8000 TPM fallback budget.
CONTEXT_CHAR_BUDGET = 14000
MAX_CHUNKS_PER_SOURCE = 3

report_generation_prompt = PromptTemplate(
    template="""
**Role:** You are an expert research analyst and writer.
Your task is to generate a comprehensive, structured research report on a topic using ONLY the provided context.

**Topic:**
{topic}

**Context:**
Passages below are grouped under source headers of the form [N] Title (URL). Use this context exclusively — no prior knowledge.
---
{context}
---

**Instructions:**
1.  **Synthesize, don't copy:** original prose for every section.
2.  **Cite inline with [N]:** every factual claim must end with the source index it came from, e.g. "Vitamin D regulates calcium absorption [2]." Use ONLY indices that appear in the context headers. Combine multiple indices where claims draw on several sources: [1][3].
3.  **Key findings:** exactly 5 distinct, insightful bullet points, each with citations.
4.  **Title:** compelling and descriptive.
5.  **Topic field:** copy the topic exactly as given above.
6.  **Do NOT write a sources or references section** — source metadata is handled outside your output.

**Output:** the structured report in the required format.
""",
    input_variables=["topic", "context"],
)


def budget_docs(docs):
    """
    Applies retrieval diversity caps and the total context budget:
    at most MAX_CHUNKS_PER_SOURCE chunks per source (first-retrieved win —
    retrieval order carries relevance), then a hard total character cap.
    """
    per_source: dict[int, int] = {}
    kept = []
    for doc in docs:
        idx = doc.metadata.get("source_index", 0)
        count = per_source.get(idx, 0)
        if count >= MAX_CHUNKS_PER_SOURCE:
            continue
        per_source[idx] = count + 1
        kept.append(doc)

    total = 0
    final = []
    for doc in kept:
        if total + len(doc.page_content) > CONTEXT_CHAR_BUDGET and final:
            break
        total += len(doc.page_content)
        final.append(doc)

    if len(final) < len(docs):
        logger.info("context budget: %d/%d retrieved chunks kept", len(final), len(docs))
    return final


def format_docs(docs):
    """Formats chunks with [N] citation handles and real metadata headers."""
    return "\n\n".join(
        f"[{doc.metadata.get('source_index', '?')}] {doc.metadata.get('title') or 'Untitled'}\n"
        f"{doc.page_content}"
        for doc in docs
    )


_CITATION_RE = re.compile(r"\[(\d{1,2})\]")


def _strip_invalid_citations(text: str, max_index: int, stats: dict) -> str:
    """Removes [N] markers outside the valid 1..max_index range."""
    def _check(match):
        n = int(match.group(1))
        if 1 <= n <= max_index:
            return match.group(0)
        stats["stripped"] = stats.get("stripped", 0) + 1
        return ""
    return _CITATION_RE.sub(_check, text)


def assemble_report(draft: ReportDraft, topic: str, sources_meta: list[dict]) -> ResearchReport:
    """
    The verification pass. Turns raw LLM output into the final report:
    - every citation index validated against the fetched-source range;
      invalid indices are stripped (fabricated citations cannot survive)
    - topic overwritten with the request value (the LLM paraphrases it sometimes)
    - citation counts computed per source
    - the source list built programmatically from real extraction metadata —
      titles and URLs the LLM never touched
    """
    max_index = len(sources_meta)
    stats: dict = {}

    executive_summary = _strip_invalid_citations(draft.executive_summary, max_index, stats)
    detailed_analysis = _strip_invalid_citations(draft.detailed_analysis, max_index, stats)
    future_implications = _strip_invalid_citations(draft.future_implications, max_index, stats)
    key_findings = [_strip_invalid_citations(f, max_index, stats) for f in draft.key_findings[:5]]

    # exactly-5 contract: schema constrains generation, but pad defensively
    while len(key_findings) < 5:
        key_findings.append(key_findings[-1] if key_findings else "")

    # corroboration counts — computed, not LLM-reported
    counts = {i: 0 for i in range(1, max_index + 1)}
    for text in [executive_summary, detailed_analysis, future_implications, *key_findings]:
        for match in _CITATION_RE.finditer(text):
            counts[int(match.group(1))] += 1

    if stats.get("stripped"):
        logger.warning("verification pass stripped %d fabricated/out-of-range citations", stats["stripped"])

    sources = [
        Source(
            title=meta.get("title") or meta["url"],
            url=meta["url"],
            key_insight="",
            citation_count=counts.get(i, 0),
        )
        for i, meta in enumerate(sources_meta, start=1)
    ]

    return ResearchReport(
        title=draft.title,
        topic=topic,  # request value — authoritative, not the LLM's copy
        executive_summary=executive_summary,
        key_findings=key_findings,
        detailed_analysis=detailed_analysis,
        future_implications=future_implications,
        sources=sources,
    )


def get_report_generation_chain(vector_store, chunks: list):
    """
    Retrieval -> budget -> format -> prompt -> structured ReportDraft.
    Assembly into the final ResearchReport happens in assemble_report.
    """
    retriever = get_retriever(vector_store, chunks)
    structured_llm = synthesis_llm.with_structured_output(ReportDraft)

    chain = (
        {
            "context": retriever | budget_docs | format_docs,
            "topic": RunnablePassthrough(),
        }
        | report_generation_prompt
        | structured_llm
    )
    return chain
