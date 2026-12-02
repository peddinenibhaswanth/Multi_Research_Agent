import logging

from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import DocumentCompressorPipeline
from langchain_community.document_transformers import EmbeddingsRedundantFilter
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

from .embeddings import get_embedding_model

logger = logging.getLogger("research-agent")


def get_retriever(vector_store, chunks: list):
    """
    Builds the ensemble retriever for one research run.

    Combines keyword search (BM25) and semantic search (vector) with equal
    weights, then applies an embedding-based redundancy filter. Takes the
    run's ephemeral vector store and its already-computed chunks — the legacy
    version re-split documents a second time for BM25, duplicating work.
    """
    vector_retriever = vector_store.as_retriever(search_kwargs={"k": 10})

    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 10

    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5],
    )

    redundant_filter = EmbeddingsRedundantFilter(embeddings=get_embedding_model())
    pipeline_compressor = DocumentCompressorPipeline(transformers=[redundant_filter])

    compression_retriever = ContextualCompressionRetriever(
        base_compressor=pipeline_compressor,
        base_retriever=ensemble_retriever,
    )
    return compression_retriever
