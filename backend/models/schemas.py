from typing import List
from pydantic import BaseModel, Field, field_validator

from config import settings


class Source(BaseModel):
    """
    A single source in the final report.

    title and url are REAL extraction metadata, assembled programmatically —
    the LLM never writes them (the legacy design had the model invent titles,
    which is why reports cited plausible-sounding pages that were never
    fetched). key_insight is deprecated (was fabricated per-source text);
    kept as an empty-string field for frontend contract stability until M3.
    citation_count is computed by the verification pass.
    """
    title: str = Field(..., description="The real extracted title of the web page.")
    url: str = Field(..., description="The URL of the source.")
    key_insight: str = Field("", description="Deprecated — empty. Was LLM-fabricated in the legacy design.")
    citation_count: int = Field(0, description="How many times this source is cited in the report body.")


class ResearchReport(BaseModel):
    """
    The final research report returned by the API.
    Assembled by the verification pass — never raw LLM output.
    """
    title: str = Field(..., description="A compelling title for the research report.")
    topic: str = Field(..., description="The original research topic provided by the user.")
    executive_summary: str = Field(..., description="A concise, high-level summary of the report's findings.")
    key_findings: List[str] = Field(
        ...,
        description="A list of exactly 5 key bullet-point findings from the research.",
        min_length=5,
        max_length=5
    )
    detailed_analysis: str = Field(..., description="An in-depth analysis of the research topic, synthesizing information from sources.")
    future_implications: str = Field(..., description="A discussion of the potential future impact and trends related to the topic.")
    sources: List[Source] = Field(..., description="Sources actually fetched, with real metadata, in ranked order.")


class ReportDraft(BaseModel):
    """
    The LLM-facing output schema — deliberately WITHOUT a sources list.
    The model cites inline as [N] where N is the index shown in the context
    headers; source metadata is assembled programmatically afterwards.
    This makes fabricated citations structurally impossible to survive:
    indices outside the fetched set are stripped by the verification pass.
    """
    title: str = Field(..., description="A compelling title for the research report.")
    topic: str = Field(..., description="The research topic, copied exactly as given.")
    executive_summary: str = Field(
        ...,
        min_length=100,
        description="A concise, high-level summary (2-4 sentences), with [N] citations inline."
    )
    key_findings: List[str] = Field(
        ...,
        description="Exactly 5 key bullet-point findings, each with [N] citations inline.",
        min_length=5,
        max_length=5
    )
    detailed_analysis: str = Field(
        ...,
        min_length=400,
        description="An in-depth analysis synthesizing the sources, with [N] citations inline."
    )
    future_implications: str = Field(
        ...,
        min_length=100,
        description="Potential future impact and trends, with [N] citations inline where applicable."
    )


class ResearchRequest(BaseModel):
    """
    Pydantic model for the incoming API request.
    """
    topic: str = Field(..., min_length=1)
    max_sources: int = Field(settings.MAX_SOURCES, gt=0, le=10, description="The maximum number of sources to use for the research. Must be between 1 and 10.")

    @field_validator("topic")
    @classmethod
    def topic_must_not_be_blank(cls, value: str) -> str:
        topic = value.strip()
        if not topic:
            raise ValueError("Topic must not be blank.")
        return topic
