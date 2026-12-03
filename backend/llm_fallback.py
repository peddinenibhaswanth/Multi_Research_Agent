"""
Explicit fallback chain — replaces RunnableWithFallbacks.

Why: the library chain's behavior became unverifiable in the failure mode that
matters most. Verified symptoms: a TimeoutError raised inside a structured-
output member escaped instead of failing over, and __getattr__ proxying
semantics (what exactly gets rebuilt, with which exception config) are
undocumented internals. The semantics we need are simple enough to own:
try each member in order; on a configured failure class, try the next;
re-raise the last failure. Nothing else.
"""
import asyncio
import logging
from typing import Any

from langchain_core.runnables import Runnable

logger = logging.getLogger("research-agent")


class FallbackChain(Runnable):
    """Ordered try-next-on-failure chain with explicit exception classes."""

    def __init__(self, members: list, exceptions: tuple, label: str = "chain", names: list | None = None):
        self.members = members
        self.exceptions = exceptions
        self.label = label
        self.names = names or [self._member_name(m) for m in members]

    def with_structured_output(self, schema, **kwargs):
        """Per-member structured output, same fallback order."""
        return FallbackChain(
            [m.with_structured_output(schema, **kwargs) for m in self.members],
            self.exceptions,
            label=f"{self.label}-structured",
            names=self.names,
        )

    def _member_name(self, member) -> str:
        inner = getattr(member, "inner", member)
        return getattr(inner, "model", getattr(inner, "model_name", type(inner).__name__))

    @staticmethod
    def _raise_if_none(result):
        # with_structured_output members can return None on parse failure
        # instead of raising — a silently broken answer. Treat it as a
        # covered failure so failover engages (verified live: draft=None
        # crashed assembly instead of trying the next model).
        if result is None:
            from langchain_core.exceptions import OutputParserException
            raise OutputParserException("structured output returned None")
        return result

    def invoke(self, input, config=None, **kwargs):
        last_exc: Exception | None = None
        for i, member in enumerate(self.members):
            try:
                result = self._raise_if_none(member.invoke(input, config, **kwargs))
                logger.info("%s answered by %s (member %d/%d)",
                            self.label, self.names[i], i + 1, len(self.members))
                return result
            except self.exceptions as exc:
                last_exc = exc
                if i < len(self.members) - 1:
                    nxt = self.names[i + 1]
                    logger.warning(
                        "%s member %s failed (%s) — falling back to %s",
                        self.label, self._member_name(member), type(exc).__name__, nxt,
                    )
                continue
        raise last_exc

    async def ainvoke(self, input, config=None, **kwargs):
        last_exc: Exception | None = None
        for i, member in enumerate(self.members):
            try:
                result = self._raise_if_none(await member.ainvoke(input, config, **kwargs))
                logger.info("%s answered by %s (member %d/%d)",
                            self.label, self.names[i], i + 1, len(self.members))
                return result
            except self.exceptions as exc:
                last_exc = exc
                if i < len(self.members) - 1:
                    nxt = self.names[i + 1]
                    logger.warning(
                        "%s member %s failed (%s) — falling back to %s",
                        self.label, self._member_name(member), type(exc).__name__, nxt,
                    )
                continue
        raise last_exc

    # bind_tools passthrough for interface completeness
    def bind_tools(self, tools, **kwargs):
        return FallbackChain(
            [m.bind_tools(tools, **kwargs) for m in self.members],
            self.exceptions,
            label=self.label,
        )
