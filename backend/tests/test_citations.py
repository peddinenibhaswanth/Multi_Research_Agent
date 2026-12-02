"""
Citation-integrity tests — the M2 guarantee: citations in the final report
can only reference pages that were actually fetched. Fabricated indices must
not survive assembly; source metadata must be real, never LLM-written.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chains.report_chain import assemble_report
from models.schemas import ReportDraft

REAL_SOURCES = [
    {"url": "https://real-a.com/article", "title": "Real Article A"},
    {"url": "https://real-b.com/paper", "title": "Real Paper B"},
    {"url": "https://real-c.com/report", "title": "Real Report C"},
]


def make_draft(**overrides):
    base = dict(
        title="T",
        topic="paraphrased-by-llm",
        executive_summary="Vitamin D supports immunity [1] and bones [2]." + "x" * 100,
        key_findings=[
            "Finding one [1]",
            "Finding two [2]",
            "Finding three [3]",
            "Finding four [1][2]",
            "Finding five",
        ],
        detailed_analysis="Deep analysis referencing [1], [2] and [3]." + "x" * 400,
        future_implications="Future work [3]." + "x" * 100,
    )
    base.update(overrides)
    return ReportDraft(**base)


def test_fabricated_citation_indices_are_stripped():
    """The core adversarial case: the LLM hallucinates sources [4], [7], [99]
    that were never fetched. None may survive."""
    draft = make_draft(
        detailed_analysis=("Claim backed by hallucinated source [7]. "
                           "Another by [99]. A real one [1]. " + "x" * 400),
        executive_summary="Summary citing fake [4] and real [2]." + "x" * 100,
    )
    report = assemble_report(draft, "real topic", REAL_SOURCES)
    for text in [report.executive_summary, report.detailed_analysis,
                 report.future_implications, *report.key_findings]:
        assert "[4]" not in text
        assert "[7]" not in text
        assert "[99]" not in text
    # valid citations survive untouched
    assert "[1]" in report.detailed_analysis
    assert "[2]" in report.executive_summary


def test_source_list_is_real_metadata_never_llm():
    draft = make_draft()
    report = assemble_report(draft, "real topic", REAL_SOURCES)
    assert [s.url for s in report.sources] == [m["url"] for m in REAL_SOURCES]
    assert [s.title for s in report.sources] == [m["title"] for m in REAL_SOURCES]
    # no field in any source was written by the LLM: the draft schema has no
    # sources field at all — nothing to copy from
    assert not hasattr(draft, "sources")


def test_topic_overwritten_with_request_value():
    draft = make_draft()  # topic field says "paraphrased-by-llm"
    report = assemble_report(draft, "the real user topic", REAL_SOURCES)
    assert report.topic == "the real user topic"


def test_citation_counts_computed():
    draft = make_draft()
    report = assemble_report(draft, "t", REAL_SOURCES)
    counts = {s.url: s.citation_count for s in report.sources}
    # [1] appears in summary(1) + findings(2) + analysis(1) = 4
    assert counts["https://real-a.com/article"] == 4
    assert counts["https://real-b.com/paper"] >= 3
    assert counts["https://real-c.com/report"] >= 2


def test_exactly_five_findings_enforced():
    """Enforcement happens at the schema level: the structured output contract
    itself rejects anything but exactly 5 findings, so non-conforming counts
    can't even exist as a draft. (Assembly additionally truncates defensively.)"""
    import pytest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        make_draft(key_findings=["a", "b", "c", "d", "e", "EXTRA-SIXTH"])
    with pytest.raises(ValidationError):
        make_draft(key_findings=["a", "b", "c"])
    # assembly defensive truncation still works if given a valid draft
    report = assemble_report(make_draft(), "t", REAL_SOURCES)
    assert len(report.key_findings) == 5


def test_uncited_sources_still_listed_with_zero_count():
    """Fetched-but-uncited sources remain in the provenance list honestly."""
    draft = make_draft(
        key_findings=["f1 [1]", "f2 [1]", "f3 [2]", "f4 [2]", "f5"],
        detailed_analysis="Only [1] and [2]." + "x" * 400,
        future_implications="No citations here either." + "x" * 100,
    )
    report = assemble_report(draft, "t", REAL_SOURCES)
    c = {s.url: s.citation_count for s in report.sources}
    assert c["https://real-c.com/report"] == 0
    assert len(report.sources) == 3  # still listed — it was really fetched
