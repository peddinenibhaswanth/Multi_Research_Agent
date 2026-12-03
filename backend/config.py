import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

# Load environment variables from .env file
load_dotenv()


class Settings(BaseSettings):
    """
    Pydantic model for application settings.
    It automatically reads environment variables.
    """
    # API Keys
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    # Optional but strongly recommended for deployment: real search API.
    # Free tier 1,000 credits/month, hard-capped, no card (tavily.com).
    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

    # ChromaDB Settings
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

    # ------------------------------------------------------------------
    # Model registry — every model name is env-overridable because model
    # retirement is a WHEN, not an IF (two hardcoded models in this project
    # died within months of each other: gemini-2.0-flash and llama-3.3-70b).
    #
    # Primaries are pinned, versioned model names. "-latest" aliases are used
    # ONLY as intermediate fallback tiers: they are availability-optimized
    # (retirement-proof) but behavior-drifting (output style can shift when
    # the provider re-points them).
    # ------------------------------------------------------------------

    # Synthesis chain (final report generation — quality matters most)
    GEMINI_SYNTHESIS_MODEL: str = os.getenv("GEMINI_SYNTHESIS_MODEL", "gemini-3.5-flash-lite")
    GEMINI_SYNTHESIS_FALLBACK: str = os.getenv("GEMINI_SYNTHESIS_FALLBACK", "gemini-3.1-flash-lite")
    GROQ_SYNTHESIS_MODEL: str = os.getenv("GROQ_SYNTHESIS_MODEL", "openai/gpt-oss-120b")

    # Fast chain (agent iterations / small auxiliary calls — high free quota)
    GEMINI_FAST_MODEL: str = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
    GEMINI_FAST_FALLBACK: str = os.getenv("GEMINI_FAST_FALLBACK", "gemini-3.1-flash-lite")
    GROQ_FAST_MODEL: str = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")

    # Per-call output budgets and failover responsiveness.
    # max_retries=1 (set in llm.py) + these timeouts mean a dead/rate-limited
    # model is abandoned in seconds, not minutes (library default is 6 retries!).
    SYNTHESIS_TIMEOUT: int = int(os.getenv("SYNTHESIS_TIMEOUT", 60))
    FAST_TIMEOUT: int = int(os.getenv("FAST_TIMEOUT", 30))
    SYNTHESIS_MAX_OUTPUT_TOKENS: int = int(os.getenv("SYNTHESIS_MAX_OUTPUT_TOKENS", 3000))
    FAST_MAX_OUTPUT_TOKENS: int = int(os.getenv("FAST_MAX_OUTPUT_TOKENS", 2048))

    # Pipeline settings (M1)
    # EMBEDDING_BACKEND: "gemini" (API-metered, zero local RAM — default everywhere)
    # or "local" (fastembed/ONNX, opt-in on machines with headroom; requires
    # manual `pip install fastembed` — deliberately not in requirements.txt
    # so Render's 512MB slug stays lean).
    EMBEDDING_BACKEND: str = os.getenv("EMBEDDING_BACKEND", "gemini")
    FETCH_MAX_CONCURRENT: int = int(os.getenv("FETCH_MAX_CONCURRENT", 6))
    FETCH_PER_HOST: int = int(os.getenv("FETCH_PER_HOST", 2))
    FETCH_MAX_BYTES: int = int(os.getenv("FETCH_MAX_BYTES", 2 * 1024 * 1024))
    FETCH_TIMEOUT: float = float(os.getenv("FETCH_TIMEOUT", 20.0))
    # Per-source extracted-text cap. Uncapped, trafilatura extraction yields
    # ~20k-100k chars/source -> ~100 chunks/source -> minutes of embedding
    # pacing against the 100-content/min free-tier cap (measured: 482 chunks
    # for 5 sources). 12k chars ~= 1,800 words — covers the substance of all
    # but the most extreme long-form articles; article substance is heavily
    # front-loaded. Keeps a 5-source run at ~60 chunks, inside one minute's
    # embedding budget with headroom for retrieval-time embeddings.
    EXTRACTION_TEXT_CAP: int = int(os.getenv("EXTRACTION_TEXT_CAP", 12000))
    CACHE_DB_PATH: str = os.getenv("CACHE_DB_PATH", "./research_cache.db")
    # Rate limiting: per-IP runs per hour + a global concurrency cap. The cap
    # is the real resource protection — it bounds simultaneous RAM/quota burn
    # absolutely, regardless of how IPs present.
    RATE_LIMIT_PER_IP_PER_HOUR: int = int(os.getenv("RATE_LIMIT_PER_IP_PER_HOUR", 6))
    MAX_CONCURRENT_RUNS: int = int(os.getenv("MAX_CONCURRENT_RUNS", 2))

    # RAG and Agent Settings
    MAX_SOURCES: int = int(os.getenv("MAX_SOURCES", 5))
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", 1000))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 200))

    class Config:
        # This allows Pydantic to read from a .env file if you have one
        # although we are using load_dotenv() explicitly.
        env_file = ".env"
        env_file_encoding = "utf-8"


# Instantiate settings
settings = Settings()
