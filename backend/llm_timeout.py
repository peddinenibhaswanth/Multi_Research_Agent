"""
Hard per-member timeout wrapper for chat models.

Why this exists — verified live: langchain-google-genai's async transport does
not honor the `timeout` parameter. A congested Gemini model HANGS without
raising, no exception means fallback chains never engage, and one degraded
provider can stall every run indefinitely (observed: 5+ minutes, zero errors).
The library-level settings (max_retries=1, timeout) only cover fast-failing
errors. This wrapper enforces a hard ceiling with asyncio.wait_for at the
model level — so failover to the next chain member happens in seconds under
EVERY failure mode, including silent hangs. TimeoutError is already in
FALLBACK_EXCEPTIONS, so the chain treats it exactly like a 429/404.
"""
import asyncio
import logging
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult

logger = logging.getLogger("research-agent")


class TimeoutChatModel(BaseChatModel):
    """Delegates to an inner chat model, enforcing a hard timeout on calls."""

    inner: Any
    hard_timeout: float

    @property
    def _llm_type(self) -> str:
        return f"timeout-{getattr(self.inner, '_llm_type', 'chat')}"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        # Sync path: the underlying google/groq sync transports DO honor their
        # timeout params (REST/requests based). Delegate directly — asyncio
        # can't help here, and the pipeline's hot path is async anyway.
        return self.inner._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    async def _agenerate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        try:
            return await asyncio.wait_for(
                self.inner._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs),
                timeout=self.hard_timeout,
            )
        except asyncio.TimeoutError:
            model_name = getattr(self.inner, "model", getattr(self.inner, "model_name", "?"))
            logger.warning(
                "hard timeout (%.0fs) hit for %s — treating as failure so fallback engages",
                self.hard_timeout, model_name,
            )
            raise TimeoutError(f"hard timeout after {self.hard_timeout}s for {model_name}")

    def with_structured_output(self, schema, **kwargs):
        # Proxy to the INNER model so provider-specific structured output
        # (gemini response_schema, groq json-schema mode) keeps working —
        # but re-wrap the result: the structured runnable internally calls the
        # inner model directly, so without this the timeout would vanish on
        # exactly the path (planner, synthesis) where it matters most.
        from langchain_core.runnables import RunnableLambda
        structured = self.inner.with_structured_output(schema, **kwargs)
        hard = self.hard_timeout

        def func(inp, config=None):
            return structured.invoke(inp, config)

        async def afunc(inp, config=None):
            try:
                return await asyncio.wait_for(structured.ainvoke(inp, config), timeout=hard)
            except asyncio.TimeoutError:
                raise TimeoutError(f"hard timeout after {hard}s (structured output)")

        return RunnableLambda(func, afunc=afunc)

    def bind_tools(self, tools, **kwargs):
        return self.inner.bind_tools(tools, **kwargs)


def wrap_with_timeout(model, seconds: float) -> TimeoutChatModel:
    return TimeoutChatModel(inner=model, hard_timeout=float(seconds))
