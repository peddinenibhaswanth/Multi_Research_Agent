# 🔬 AI Research Assistant Agent

An AI research pipeline that investigates any topic — plans investigative angles, searches and fetches real web sources in parallel, and generates a structured report whose citations can **only** reference pages that were actually fetched — streamed to a React frontend in real time.

---

## 🚀 Demo

> **Live Demo:** [Multi Research Agent](https://multi-research-agent-ashen.vercel.app/)

---

## 🧠 How It Works — Plan-and-Execute Pipeline

```
User enters a topic
        ↓
Query Planner (1 small LLM call) → 4–5 diverse investigative angles
        ↓
Parallel web search (Tavily API, scraping fallback) → domain-diverse URL selection
        ↓
Parallel fetching (async) — SSRF-validated, redirect-chain-checked,
trafilatura extraction, quality gates drop thin/bot-walled pages
        ↓
Content chunked → embedded (rate-limited) → ephemeral per-run ChromaDB
        ↓
Hybrid retrieval (BM25 + semantic) → token-budgeted context
        ↓
Synthesis (1 LLM call) writes report with inline [N] citations
        ↓
Verification pass: citations validated against fetched sources —
fabricated references structurally impossible
        ↓
NDJSON stream → real-time progress in React frontend
```

**Why not a ReAct agent loop?** The original version used one. Measurement showed it contributed nothing but URL selection at 5–9 LLM calls and 3–6 minutes per run — and modern tool-calling-native models structurally cannot drive text-ReAct. The intelligent part of research (decomposing a topic into angles) costs one small call; everything else is more reliable as deterministic, testable code.

---

## ✨ Features

- 🧭 **LLM query planner** — decomposes topics into diverse investigative angles in one call
- ⚡ **Fast** — ~23s cold runs (measured in production), instant on cache hit; 2 LLM calls per run total
- 📡 **Real-time streaming** — NDJSON stage events with true end-to-end cancellation (client abort stops server work)
- 🔗 **Citation integrity** — citations structurally constrained to actually-fetched sources; the LLM never writes titles/URLs, the final source list is assembled programmatically from real metadata
- 🛡️ **SSRF-hardened fetching** — DNS resolution validation, private/loopback blocking, redirect-chain re-validation, HTML-only enforcement
- 🔄 **Multi-provider LLM fallback chains** — Gemini lite tier → Groq gpt-oss, with measured failover in seconds; dead or congested models are skipped automatically
- 🔍 **Resilient search** — Tavily API primary; automatic degradation to scraping engines (never breaks, just degrades)
- 💾 **Two-layer caching** — scrape cache + report cache in SQLite; repeat topics return in <1s
- ⏱️ **Rate limiting** — per-IP hourly caps + global concurrency cap, correct behind proxies
- 📥 **Export** — download reports as JSON or text

---

## 🛠️ Tech Stack

### Backend
| Technology | Purpose |
|---|---|
| Python + FastAPI | Async API server, NDJSON streaming |
| LangChain | LLM chains, structured output, hybrid retrieval |
| Gemini 3.x flash-lite → Groq gpt-oss | Fallback-ordered LLM chains (all env-configurable) |
| Gemini embedding-001 | Embeddings (client-side sliding-window rate limiter) |
| ChromaDB | Ephemeral per-run vector store |
| Tavily / ddgs | Web search (API primary, scraping fallback) |
| trafilatura + httpx | Parallel article extraction |
| SQLite | Two-layer caching |
| Pydantic | Structured output validation |

### Frontend
| Technology | Purpose |
|---|---|
| React 19 + TypeScript | UI framework |
| Vite | Build tool and dev server |
| fetch streaming reader | NDJSON consumption with abort support |

---

## ⚙️ Setup

### Backend
```bash
cd backend
pip install -r requirements.txt
# copy .env.example to .env and fill in keys:
#   GOOGLE_API_KEY  (required) — aistudio.google.com
#   GROQ_API_KEY    (required) — console.groq.com
#   TAVILY_API_KEY  (recommended) — tavily.com, free 1,000 credits/month, no card
python main.py
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

All model names are env-overridable — see `.env.example`. The startup probe generation-pings every chain member at boot and reports truthful availability in the logs.

---

## 📊 Measured production numbers

| Metric | Value |
|---|---|
| Cold run latency | ~23s |
| Cached repeat | <1s |
| LLM calls per run | 2 |
| Failover through dead models | ~5s |
| Backend tests | 29 passing |

---

## 📁 Project Structure

```
research-agent/
├── backend/
│   ├── main.py               # FastAPI: streaming endpoint, rate limiting, cache
│   ├── llm.py / llm_fallback.py   # model registry, explicit fallback chains
│   ├── pipeline/
│   │   ├── core.py           # orchestrator + stage events
│   │   ├── planner.py        # query planning call
│   │   ├── search.py         # Tavily primary, scraping fallback, selection
│   │   ├── fetch.py          # parallel async fetch + extraction
│   │   ├── ssrf.py           # URL validation, redirect-chain checks
│   │   └── cache.py          # SQLite scrape + report cache
│   ├── chains/report_chain.py  # citation-by-index synthesis + verification
│   ├── rag/                  # embeddings (rate-limited), retrieval, vector store
│   └── tests/                # 29 tests: SSRF, extraction, selection, citations
└── frontend/src/App.tsx      # streaming UI, progress, cancellation, citations
```
