import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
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
from agent.research_agent import run_agent_and_get_scraped_texts
from rag.vector_store import add_texts_to_vector_store
from chains.report_chain import get_report_generation_chain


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

@app.post("/api/research", response_model=ResearchReport, tags=["Research"])
async def research_endpoint(request: ResearchRequest):
    """
    The main endpoint to trigger the AI research agent.
    It takes a topic and max_sources, runs the full research pipeline,
    and returns a structured research report.
    """
    try:
        # Define a synchronous function to run the entire pipeline
        def sync_pipeline():
            # 1. Run the ReAct agent to search and scrape web content
            texts = run_agent_and_get_scraped_texts(request.topic, request.max_sources)
            if not texts:
                return None, "Could not find or scrape any relevant sources. Please try a different topic."

            # 2. Create a unique collection name
            collection_name = create_collection_name(request.topic)

            # 3. Add texts to vector store
            # add_texts_to_vector_store(texts, collection_name)
            try:
                add_texts_to_vector_store(texts, collection_name)
            except ValueError as ve:
                return None, str(ve)

            # 4. Create the report generation chain
            report_chain = get_report_generation_chain(collection_name, texts)

            # 5. Invoke the chain to generate the final report
            print("--- Generating final report ---")
            final_report = report_chain.invoke(request.topic)
            print("--- Final report generated ---")
            return final_report, None

        # Run the synchronous pipeline in a thread pool to avoid blocking the event loop
        final_report, error_message = await run_in_threadpool(sync_pipeline)

        if error_message:
            raise HTTPException(status_code=404, detail=error_message)

        return final_report

    except Exception as e:
        print("\n===== FULL ERROR =====")
        traceback.print_exc()
        print("======================\n")

        raise HTTPException(
            status_code=500,
            detail=f"An unexpected error occurred: {e}"
        )
if __name__ == "__main__":
    """
    Main entry point to run the FastAPI application using uvicorn.
    """
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
