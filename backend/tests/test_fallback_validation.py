"""Bug 1 regression: malformed model output must trigger fallback.

If a model answers but its output fails schema validation/parsing, the
error class must be covered by FALLBACK_EXCEPTIONS so the chain tries the
next member instead of killing the run.
"""
from pydantic import ValidationError
from langchain_core.exceptions import OutputParserException

from llm import FALLBACK_EXCEPTIONS
from llm_fallback import FallbackChain


def test_fallback_exceptions_cover_validation_and_parse_errors():
    assert ValidationError in FALLBACK_EXCEPTIONS
    assert OutputParserException in FALLBACK_EXCEPTIONS


class _Bomb:
    def __init__(self, exc):
        self.exc = exc

    def invoke(self, input, config=None, **kwargs):
        raise self.exc


class _Ok:
    def invoke(self, input, config=None, **kwargs):
        return "answered"


def test_chain_fails_over_on_output_parser_error():
    chain = FallbackChain(
        [_Bomb(OutputParserException("bad output")), _Ok()],
        FALLBACK_EXCEPTIONS,
    )
    assert chain.invoke("x") == "answered"


def test_chain_still_raises_uncovered_exceptions():
    class OtherError(Exception):
        pass

    chain = FallbackChain([_Bomb(OtherError("bug")), _Ok()], FALLBACK_EXCEPTIONS)
    try:
        chain.invoke("x")
        assert False, "uncovered exception must propagate, not fail over"
    except OtherError:
        pass
