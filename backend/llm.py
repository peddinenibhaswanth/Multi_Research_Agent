"""
LLM registry: multi-model, multi-provider fallback chains.

Design notes (see docs/ for full reasoning):
- Every chain member uses max_retries=1 and an explicit timeout. Library
  defaults (6 retries, no timeout on Gemini) mean a dead or rate-limited model
  blocks for MINUTES before failover; these settings make failover happen in
  seconds. One retry is kept to absorb genuine transient network blips —
  retrying quota/not-found failures is pointless by definition.
- Fallback triggers cover the failure modes that actually happen in practice:
  rate limits/quota (ResourceExhausted, Groq RateLimitError), retired/removed
  models (NotFound on both providers), server errors, and deadline/timeouts.
  Authentication errors are deliberately NOT included: a bad key fails fast
  and loud at startup instead of silently degrading every call.
- Two chains exist because free-tier quotas differ per model class:
  the synthesis chain optimizes report quality; the fast chain optimizes
  quota economy and latency for small iterative calls.
"""
import logging

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from google.api_core.exceptions import (
    ResourceExhausted,
    NotFound as GoogleNotFound,
    ServiceUnavailable,
    DeadlineExceeded,
    InternalServerError as GoogleInternalServerError,
)
from groq import (
    RateLimitError as GroqRateLimitError,
    APITimeoutError as GroqAPITimeoutError,
    InternalServerError as GroqInternalServerError,
    NotFoundError as GroqNotFoundError,
)

from config import settings
from llm_timeout import wrap_with_timeout
from llm_fallback import FallbackChain

from pydantic import ValidationError
from langchain_core.exceptions import OutputParserException

logger = logging.getLogger(__name__)

FALLBACK_EXCEPTIONS = (
    # Model-quality failures: output that fails schema validation or parsing.
    # A model that answers but breaks the report contract (thin analysis,
    # wrong finding count) must fail over like any other failure — smaller
    # backup models are exactly where schema compliance is weakest.
    ValidationError,
    OutputParserException,
    # Google (Gemini) failure classes
    ResourceExhausted,
    GoogleNotFound,
    ServiceUnavailable,
    DeadlineExceeded,
    GoogleInternalServerError,
    # Groq failure classes
    GroqRateLimitError,
    GroqAPITimeoutError,
    GroqInternalServerError,
    GroqNotFoundError,
    # Generic timeout
    TimeoutError,
)


def _build_gemini(model: str, *, timeout: int, max_output_tokens: int) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=settings.GOOGLE_API_KEY,
        temperature=0,
        max_output_tokens=max_output_tokens,
        max_retries=1,
        timeout=timeout,
    )


def _build_groq(model: str, *, timeout: int, max_tokens: int) -> ChatGroq:
    return ChatGroq(
        model_name=model,
        groq_api_key=settings.GROQ_API_KEY,
        temperature=0,
        max_tokens=max_tokens,
        max_retries=1,
        request_timeout=timeout,
    )


def build_fallback_chain(specs: list[tuple[str, str]], *, timeout: int, max_tokens: int):
    """
    Builds a RunnableWithFallbacks from an ordered list of (provider, model) specs.
    Providers are tried in order; the first is the primary.
    """
    models = []
    for provider, model in specs:
        if provider == "gemini":
            built = _build_gemini(model, timeout=timeout, max_output_tokens=max_tokens)
        elif provider == "groq":
            built = _build_groq(model, timeout=timeout, max_tokens=max_tokens)
        else:
            raise ValueError(f"Unknown provider in chain spec: {provider}")
        # Hard ceiling slightly above the transport timeout: the transport
        # handles fast errors; this backstops silent hangs (verified: the
        # gemini async transport does not honor its own timeout param).
        models.append(wrap_with_timeout(built, timeout + 5))

    return FallbackChain(models, FALLBACK_EXCEPTIONS, names=[f"{p}/{m}" for p, m in specs])


def build_synthesis_llm():
    """Chain for the final report generation — quality-optimized."""
    return build_fallback_chain(
        [
            ("gemini", settings.GEMINI_SYNTHESIS_MODEL),
            ("gemini", settings.GEMINI_SYNTHESIS_FALLBACK),
            ("groq", settings.GROQ_SYNTHESIS_MODEL),
            ("groq", settings.GROQ_FAST_MODEL),
        ],
        timeout=settings.SYNTHESIS_TIMEOUT,
        max_tokens=settings.SYNTHESIS_MAX_OUTPUT_TOKENS,
    )


def build_fast_llm():
    """Chain for agent iterations and small auxiliary calls — quota/latency-optimized."""
    return build_fallback_chain(
        [
            ("gemini", settings.GEMINI_FAST_MODEL),
            ("gemini", settings.GEMINI_FAST_FALLBACK),
            ("groq", settings.GROQ_FAST_MODEL),
        ],
        timeout=settings.FAST_TIMEOUT,
        max_tokens=settings.FAST_MAX_OUTPUT_TOKENS,
    )


# Process-wide chains (stateless runnables — safe to share).
# synthesis_llm: used by the report generation chain.
# fast_llm: used by the research agent loop.
synthesis_llm = build_synthesis_llm()
fast_llm = build_fast_llm()
