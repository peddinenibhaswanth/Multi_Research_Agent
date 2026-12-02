"""
Per-run ephemeral vector store.

Corrections vs the legacy design:
- In-memory ephemeral Chroma client per run — the old persistent store leaked
  a permanent collection per run (7 orphaned duplicates accumulated locally;
  unbounded growth). Research context is single-use; nothing here deserves
  persistence. (Cross-run caching is an M4 concern and belongs at the report
  layer, not the embedding layer.)
- Chunks carry REAL metadata — source URL and extracted page title — instead
  of URL-only. Trafilatura titles flow into the store here.
- Exact-duplicate chunks are dropped before embedding: overlapping content
  across sources (syndicated text, quotes) otherwise burns embedding quota
  and retrieval budget on copies.
"""
import hashlib
import logging
from typing import TypedDict

import chromadb
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from config import settings
from .embeddings import get_embedding_model

logger = logging.getLogger("research-agent")


class ScrapedSource(TypedDict, total=False):
    url: str
    text: str
    title: str


def create_ephemeral_vector_store(collection_name: str) -> tuple[Chroma, chromadb.ClientAPI]:
    """
    Creates an in-memory vector store for a single research run.
    Returns (store, client) — the client handle is needed for cleanup.
    """
    client = chromadb.EphemeralClient()
    store = Chroma(
        collection_name=collection_name,
        embedding_function=get_embedding_model(),
        client=client,
    )
    return store, client


def create_source_documents(sources: list[ScrapedSource]) -> list[Document]:
    """
    Converts extracted source objects into LangChain documents carrying
    real metadata (url + extracted title).
    """
    return [
        Document(
            page_content=source["text"],
            metadata={
                "source": source["url"],
                "title": source.get("title") or "",
                # 1-based index — the citation handle the LLM uses inline.
                # Positional in ranked order, so [1] is always the best-ranked source.
                "source_index": idx,
            },
        )
        for idx, source in enumerate(sources, start=1)
        if source.get("text") and source.get("url")
    ]


def split_source_documents(documents: list[Document]) -> list[Document]:
    """Splits source documents into chunks using the shared RAG chunking settings."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        length_function=len,
    )
    return text_splitter.split_documents(documents)


def dedupe_chunks(chunks: list[Document]) -> list[Document]:
    """Drops exact-duplicate chunk content (normalized whitespace-insensitive)."""
    seen: set[str] = set()
    unique = []
    for chunk in chunks:
        fingerprint = hashlib.sha1(
            " ".join(chunk.page_content.split()).encode("utf-8")
        ).hexdigest()
        if fingerprint not in seen:
            seen.add(fingerprint)
            unique.append(chunk)
    dropped = len(chunks) - len(unique)
    if dropped:
        logger.info("ingestion dedupe dropped %d duplicate chunks", dropped)
    return unique


def ingest_sources(store: Chroma, sources: list[ScrapedSource]) -> list[Document]:
    """
    Documents -> chunks -> dedupe -> embed -> store.
    Returns the final chunked documents (needed for the BM25 retriever leg).
    Raises ValueError when nothing usable remains.
    """
    documents = create_source_documents(sources)
    chunks = dedupe_chunks(split_source_documents(documents))
    logger.info("ingestion: %d sources -> %d unique chunks", len(documents), len(chunks))

    if not chunks:
        raise ValueError(
            "No usable content could be extracted from the sources. "
            "Try a different research topic."
        )

    store.add_documents(chunks)
    return chunks
