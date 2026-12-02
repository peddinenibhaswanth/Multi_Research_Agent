import logging
import threading
import time
from collections import deque

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import settings

logger = logging.getLogger("research-agent")

_embedding_model = None


class RetryingEmbeddings(Embeddings):
    """
    Duck-typed wrapper around GoogleGenerativeAIEmbeddings providing:
    1. Client-side rate limiting (sliding-window throttle) and
    2. Retry-with-backoff for residual transient 429s.

    Why this exists — measured live behavior of the free tier:
    - gemini-embedding-001 quota is 100 embedding contents/minute, counted
      PER CONTENT inside batch requests (a 100-doc batch consumes ~100 units).
    - A single research run ingests 100+ chunks, then re-embeds retrieved
      docs in the redundancy filter — one run can exceed the minute budget.
    - Naive retry is a death spiral: a partially-completed batch call that
      429s gets fully re-sent, re-burning the quota that caused the failure.

    The throttle paces consumption so the window never saturates in the first
    place; retries remain as a safety net (quota is shared per-project, so
    overlapping consumers can still collide). Small workloads run at full
    speed — the throttle only engages near the cap.
    """

    def __init__(self, inner, max_attempts: int = 4, base_delay: float = 4.0,
                 rpm_budget: int = 90, slice_size: int = 50):
        self._inner = inner
        self._max_attempts = max_attempts
        self._base_delay = base_delay
        self._budget = rpm_budget          # contents per 60s sliding window
        self._slice_size = slice_size      # sub-batch size; caps retry re-send cost
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    # ---------------- rate limiting ----------------

    def _throttle(self, n: int) -> None:
        """Block until embedding n more contents fits the sliding-window budget."""
        while True:
            with self._lock:
                now = time.monotonic()
                while self._timestamps and now - self._timestamps[0] > 60.0:
                    self._timestamps.popleft()
                if len(self._timestamps) + n <= self._budget:
                    self._timestamps.extend([now] * n)  # reserve capacity
                    return
                sleep_for = 60.0 - (now - self._timestamps[0]) + 0.5
            logger.info(
                "embedding budget saturated (%d/%d in window) — pacing %.1fs",
                len(self._timestamps), self._budget, sleep_for,
            )
            time.sleep(sleep_for)

    # ---------------- retry ----------------

    @staticmethod
    def _is_rate_limit(exc: Exception) -> bool:
        chain = [exc]
        cause = getattr(exc, "__cause__", None)
        while cause is not None:
            chain.append(cause)
            cause = getattr(cause, "__cause__", None)
        for err in chain:
            if type(err).__name__ == "ResourceExhausted":
                return True
            if "429" in str(err):
                return True
        return False

    def _call_with_retry(self, fn, *args, **kwargs):
        delay = self._base_delay
        for attempt in range(1, self._max_attempts + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                if not self._is_rate_limit(exc) or attempt == self._max_attempts:
                    raise
                logger.warning(
                    "embedding rate-limited despite pacing (attempt %d/%d) — retrying in %.0fs",
                    attempt, self._max_attempts, delay,
                )
                time.sleep(delay)
                delay *= 2

    # ---------------- Embeddings interface ----------------

    def embed_documents(self, texts):
        # Slice into smaller batches: caps the re-send cost of a partial failure
        # and interleaves throttle checkpoints instead of one giant burst.
        results = []
        for i in range(0, len(texts), self._slice_size):
            slice_ = texts[i:i + self._slice_size]
            self._throttle(len(slice_))
            results.extend(self._call_with_retry(self._inner.embed_documents, slice_))
        return results

    def embed_query(self, text):
        self._throttle(1)
        return self._call_with_retry(self._inner.embed_query, text)

    async def aembed_documents(self, texts):
        # Async variants are unused in the current (synchronous) pipeline.
        return await self._inner.aembed_documents(texts)

    async def aembed_query(self, text):
        return await self._inner.aembed_query(text)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def get_embedding_model():
    """
    Returns the configured embedding backend.

    - "gemini" (default): API-metered, zero local RAM. Wrapped in the
      rate-limiting retry wrapper — mandatory on the free tier.
    - "local": fastembed/ONNX running on-device. Zero quota cost, ~200MB RAM
      (vs 1-2GB for torch-based sentence-transformers — the reason fastembed
      was chosen). Opt-in for machines with headroom; NOT for Render's 512MB
      free instance, where the model would also re-download on every
      spin-down. Requires manual `pip install fastembed` — deliberately not
      in requirements.txt so the Render slug stays lean.
    """
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model

    backend = settings.EMBEDDING_BACKEND.lower()
    if backend == "local":
        try:
            from langchain_community.embeddings import FastEmbedEmbeddings
        except ImportError as exc:
            raise RuntimeError(
                "EMBEDDING_BACKEND=local requires fastembed — install it manually "
                "with `pip install fastembed` (kept out of requirements.txt intentionally)"
            ) from exc
        print("--- Initializing local fastembed model (ONNX) ---")
        _embedding_model = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
        print("--- Local embedding model ready ---")
    else:
        print("--- Initializing Google embedding model ---")
        inner = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=settings.GOOGLE_API_KEY
        )
        _embedding_model = RetryingEmbeddings(inner)
        print("--- Google embedding model ready ---")
    return _embedding_model
