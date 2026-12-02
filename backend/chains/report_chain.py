from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

from rag.retriever import get_retriever
from models.schemas import ResearchReport
from llm import synthesis_llm

report_generation_prompt = PromptTemplate(
    template="""
**Role:** You are an expert research analyst and writer.
Your task is to generate a comprehensive, structured, and well-written research report on a specific topic using the provided context.

**Topic:**
{topic}

**Context:**
Here is the information gathered from various online sources. Use this context exclusively to generate the report. Do not use any prior knowledge.
---
{context}
---

**Instructions:**
1.  **Analyze the Context:** Carefully read and understand the provided text.
2.  **Structure the Report:** Generate a report that strictly follows the required JSON schema.
3.  **Synthesize, Don't Copy:** Do not copy-paste from the context. Synthesize the information to create original content for each section of the report.
4.  **Key Findings:** The 'key_findings' section must contain exactly 5 distinct and insightful bullet points.
5.  **Citations:** For every claim or piece of data in your report, you must cite the source. The context provided includes metadata with source information for each chunk. Use this to build the 'sources' list in the final report.
6.  **Title:** Create a compelling and descriptive title for the report.

**Output:**
Produce the final report in the specified JSON format. Ensure all fields are populated correctly.
""",
    input_variables=["topic", "context"],
)


def format_docs(docs):
    """Formats retrieved documents into a single context string with real metadata."""
    return "\n\n".join(
        f"Source: {doc.metadata.get('title') or 'Untitled'} ({doc.metadata.get('source', 'N/A')})\n"
        f"Content: {doc.page_content}"
        for doc in docs
    )


def get_report_generation_chain(vector_store, chunks: list):
    """
    Creates the LCEL chain for the final report: retrieve -> format -> prompt
    -> structured LLM. Takes the run's ephemeral store and its chunks.
    """
    retriever = get_retriever(vector_store, chunks)
    structured_llm = synthesis_llm.with_structured_output(ResearchReport)

    chain = (
        {
            "context": retriever | format_docs,
            "topic": RunnablePassthrough(),
        }
        | report_generation_prompt
        | structured_llm
    )
    return chain
