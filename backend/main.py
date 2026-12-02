import uvicorn
import time
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import asyncio
import json
import logging
import urllib.request
import uuid
import re
import nest_asyncio
import traceback
import os

# Apply the patch to allow nested asyncio event loops
nest_asyncio.apply()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("research-agent")

from config import settings
from models.schemas import ResearchRequest, ResearchReport
from pipeline.core import run_research_pipeline
from pipeline.cache import get_cached_report, store_report


def _ping_gemini(model: str, timeout: int = 15) -> str | None:
    """Returns None if the model generates, else an error string."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
        f":generateContent?key={settings.GOOGLE_API_KEY}"
    )
    body = json.dumps({
        "contents": [{"parts": [{"text": "Say OK"}]}],
        "generationConfig": {"maxOutputTokens": 8},
    }).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return None if resp.status == 200 else f"HTTP {resp.status}"
    except Exception as exc:
        return str(exc)[:120]


def _ping_groq(model: str, timeout: int = 15) -> str | None:
    """Returns None if the model generates, else an error string."""
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Say OK"}],
        "max_tokens": 8,
    }).encode()
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.GROQ_API_KEY}",
            # Plain urllib user-agents get 403s from Cloudflare bot protection
            # even though the real groq client works fine — mimic it.
            "User-Agent": "groq-python/0.37.1",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return None if resp.status == 200 else f"HTTP {resp.status}"
    except Exception as exc:
        return str(exc)[:120]


def probe_provider_models() -> None:
    """
    Startup liveness probe: generation-pings every fallback-chain member with
    an ~8-token request. Never raises; degradation is reported as warnings.

    Why generation pings instead of list-models: list-models is proven
    unreliable for this purpose — Google keeps retired-for-you models in the
    list (verified live: gemini-2.5-flash-lite was listed but generation
    returns 404 "no longer available to new users"). Cost is a few tokens per
    model per boot — negligible against free-tier daily quotas of 100k+.
    """
    chain_members = [
        ("gemini", settings.GEMINI_SYNTHESIS_MODEL, _ping_gemini),
        ("gemini", settings.GEMINI_SYNTHESIS_FALLBACK, _ping_gemini),
        ("gemini", settings.GEMINI_FAST_MODEL, _ping_gemini),
        ("gemini", settings.GEMINI_FAST_FALLBACK, _ping_gemini),
        ("groq", settings.GROQ_SYNTHESIS_MODEL, _ping_groq),
        ("groq", settings.GROQ_FAST_MODEL, _ping_groq),
    ]
    for provider, member, ping in chain_members:
        if provider == "gemini" and not settings.GOOGLE_API_KEY:
            logger.warning("startup probe: GOOGLE_API_KEY is empty")
            continue
        if provider == "groq" and not settings.GROQ_API_KEY:
            logger.warning("startup probe: GROQ_API_KEY is empty")
            continue
        err = ping(member)
        if err is None:
            logger.info("startup probe: %s/%s GENERATES OK", provider, member)
        else:
            logger.warning(
                "startup probe: %s/%s FAILED (%s) — chain will skip it via fallback",
                provider, member, err,
            )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fire-and-forget probe in a worker thread — startup is never blocked by it,
    # and the probe itself is short-lived (list-models calls with 10 s timeouts).
    asyncio.get_event_loop().run_in_executor(None, probe_provider_models)
    yield


# Initialize FastAPI app
app = FastAPI(
    title="AI Research Assistant API",
    description="An API for conducting AI-powered research and generating reports.",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS
origins = [
    "http://localhost:5173",  # Default Vite dev server
    "http://127.0.0.1:5173",
    "https://multi-research-agent-ashen.vercel.app",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def create_collection_name(topic: str) -> str:
    """Creates a sanitized, unique collection name for ChromaDB."""
    # Sanitize the topic to be a valid collection name
    sanitized = re.sub(r'[^a-zA-Z0-9_]', '_', topic).lower()
    # Truncate to a reasonable length
    sanitized = sanitized[:50]
    # Add a unique identifier
    return f"{sanitized}_{uuid.uuid4().hex[:8]}"

@app.get("/api/health", tags=["Health"])
async def health_check():
    """
    Health check endpoint to ensure the API is running.
    """
    return {"status": "ok"}

# ------------------------------------------------------------------
# Rate limiting + concurrency control
# ------------------------------------------------------------------
# Per-IP sliding window: protects the free-tier quota from any single
# visitor. Global concurrency cap: the real resource protection — bounds
# simultaneous RAM/CPU/quota burn absolutely, however IPs present.
# Requires uvicorn --proxy-headers --forwarded-allow-ips '*' on Render so
# request.client.host is the visitor's real IP, not the proxy's.
_run_timestamps: dict[str, list[float]] = {}
_run_semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_RUNS)


def check_rate_limit(client_ip: str) -> int | None:
    """Returns seconds to wait if the IP is over budget, else None."""
    now = time.time()
    window = now - 3600
    timestamps = [t for t in _run_timestamps.get(client_ip, []) if t > window]
    _run_timestamps[client_ip] = timestamps
    if len(timestamps) >= settings.RATE_LIMIT_PER_IP_PER_HOUR:
        return int(timestamps[0] + 3600 - now) + 1
    timestamps.append(now)
    return None


@app.post("/api/research", tags=["Research"])
async def research_endpoint(request: ResearchRequest, raw: Request):
    """
    Streams the research pipeline as NDJSON events (one JSON object per line):
      {"type": "stage", "stage": "...", "data": {...}}  — real pipeline progress
      {"type": "report", "report": {...}, "cache_hit": bool, "elapsed_seconds": n}
      {"type": "error", "detail": "..."}                — user-safe failure
    Consumed with fetch() + response.body.getReader() on the frontend.
    Cancellation: when the client disconnects, the stream write fails, the
    generator closes, and the pipeline task is cancelled — quota burn stops.
    """
    client_ip = raw.client.host if raw.client else "unknown"
    wait = check_rate_limit(client_ip)
    if wait is not None:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit reached — up to {settings.RATE_LIMIT_PER_IP_PER_HOUR} runs per hour. Try again in ~{wait // 60 + 1} minutes.",
        )

    if _run_semaphore.locked():
        raise HTTPException(
            status_code=429,
            detail="The service is busy with other research runs right now — please retry in a minute.",
        )

    async def event_stream():
        queue: asyncio.Queue = asyncio.Queue()

        async def on_event(stage: str, data: dict):
            await queue.put({"type": "stage", "stage": stage, "data": data})

        async def runner():
            async with _run_semaphore:
                try:
                    cached = get_cached_report(request.topic, request.max_sources)
                    if cached is not None:
                        await queue.put({"type": "stage", "stage": "cache", "data": {}})
                        await queue.put({"type": "report", "report": cached["report"],
                                         "cache_hit": True, "elapsed_seconds": 0})
                        return
                    result = await run_research_pipeline(request.topic, request.max_sources, on_event)
                    report = result["report"]
                    payload = report.model_dump()
                    store_report(request.topic, request.max_sources, {"report": payload})
                    await queue.put({"type": "report", "report": payload,
                                     "cache_hit": False,
                                     "elapsed_seconds": result["elapsed_seconds"]})
                except ValueError as ve:
                    await queue.put({"type": "error", "detail": str(ve)})
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.error("pipeline error: " + traceback.format_exc())
                    await queue.put({"type": "error", "detail": f"An unexpected error occurred: {exc}"})
                finally:
                    await queue.put(None)

        task = asyncio.create_task(runner())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield json.dumps(item) + chr(10)
        finally:
            # client disconnected or stream finished — stop quota burn either way
            if not task.done():
                task.cancel()

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


if __name__ == "__main__":
    """
    Main entry point to run the FastAPI application using uvicorn.
    """
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
