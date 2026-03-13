"""
==============================================================================
File: app/retrieval.py
Project: Semantic Search Module - AI Research Assistant
Course: CS-4015 Agentic AI | Homework 1, Phase 1
Author: Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
==============================================================================

Description:
    Semantic retrieval module for the Semantic Search application.
    Provides high-level search functionality that combines the vector store
    and embedding model to perform semantic similarity search on academic
    documents.

    Key Capabilities:
    - Single query semantic search with configurable top-k
    - Batch query execution for analysis and evaluation
    - Result formatting with relevance scores and metadata
    - Cross-model comparison for retrieval quality analysis

    Search results are returned as structured dictionaries containing
    the document content, relevance score, source metadata, and ranking
    position for clear display in the GUI.

Linked Files:
    - app/config.py              : Imports RETRIEVAL_CONFIG
    - app/vector_store_manager.py : Uses vector store for similarity search
    - app/embeddings_manager.py  : Uses embedding model for query encoding
    - app/gui.py                 : Called from Search and Analysis tabs
    - app/utils.py               : Uses logger, Timer, truncate_text
==============================================================================
"""

from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document

from app.config import RETRIEVAL_CONFIG
from app.utils import Timer, format_duration, logger, truncate_text
from app.vector_store_manager import VectorStoreManager


# ============================================================================
# Search Result Data Structure
# ============================================================================

def format_search_result(
    rank: int,
    document: Document,
    score: float,
    db_type: str = "FAISS",
) -> Dict[str, Any]:
    """
    Format a single search result into a structured dictionary.

    Args:
        rank: The ranking position (1-based).
        document: The LangChain Document object.
        score: The similarity/distance score from the vector store.
        db_type: The vector database type (affects score interpretation).

    Returns:
        Dictionary containing formatted result with all relevant fields.
    """
    # For FAISS, lower score = more similar (L2 distance)
    # For Chroma, higher score = more similar (cosine similarity)
    # We normalize to show relevance as a percentage-like score
    if db_type == "FAISS":
        # Convert L2 distance to a similarity-like score (0-1 range approx)
        relevance = max(0.0, 1.0 / (1.0 + score))
    else:
        # Chroma returns cosine distance, convert to similarity
        relevance = max(0.0, 1.0 - score)

    return {
        "rank": rank,
        "content": document.page_content,
        "preview": truncate_text(document.page_content, max_length=300),
        "score": round(score, 6),
        "relevance": round(relevance * 100, 2),  # as percentage
        "source": document.metadata.get("source", "Unknown"),
        "file_type": document.metadata.get("file_type", ""),
        "chunk_index": document.metadata.get("chunk_index", "N/A"),
        "total_chunks": document.metadata.get("total_chunks", "N/A"),
        "content_length": len(document.page_content),
        "metadata": document.metadata,
    }


# ============================================================================
# Semantic Search Engine
# ============================================================================

class SemanticSearchEngine:
    """
    High-level semantic search engine that orchestrates vector store queries
    and formats results for display.

    This class provides the main search interface used by the Streamlit GUI,
    supporting single queries, batch queries, and cross-model analysis.

    Attributes:
        vector_store_manager (VectorStoreManager): The vector store to search.
        default_top_k (int): Default number of results to return.

    Usage:
        engine = SemanticSearchEngine(vector_store_manager)
        results = engine.search("What is machine learning?", top_k=5)
    """

    def __init__(
        self,
        vector_store_manager: VectorStoreManager,
        default_top_k: int = None,
    ):
        """
        Initialize the semantic search engine.

        Args:
            vector_store_manager: An initialized VectorStoreManager instance.
            default_top_k: Default number of results to return.
        """
        self.vector_store_manager = vector_store_manager
        self.default_top_k = default_top_k or RETRIEVAL_CONFIG["default_top_k"]

    def search(
        self,
        query: str,
        top_k: int = None,
    ) -> Dict[str, Any]:
        """
        Perform a semantic search for the given query.

        Args:
            query: The natural language search query.
            top_k: Number of top results to return. Uses default if None.

        Returns:
            Dictionary containing:
            - query: The original query text
            - top_k: The k value used
            - results: List of formatted result dictionaries
            - total_results: Number of results returned
            - search_time: Time taken for the search
            - db_type: The vector database type used

        Raises:
            RuntimeError: If the vector store is not initialized.
            ValueError: If the query is empty.
        """
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        query = query.strip()
        k = top_k or self.default_top_k

        if not self.vector_store_manager.is_initialized:
            raise RuntimeError(
                "Vector store is not ready. Please upload documents "
                "and generate embeddings first."
            )

        logger.info(f"Executing search: query='{query[:80]}', top_k={k}")

        try:
            with Timer() as t:
                raw_results = self.vector_store_manager.similarity_search(
                    query=query, k=k
                )

            # Format results
            formatted_results = []
            for rank, (doc, score) in enumerate(raw_results, start=1):
                result = format_search_result(
                    rank=rank,
                    document=doc,
                    score=score,
                    db_type=self.vector_store_manager.db_type,
                )
                formatted_results.append(result)

            search_output = {
                "query": query,
                "top_k": k,
                "results": formatted_results,
                "total_results": len(formatted_results),
                "search_time": format_duration(t.elapsed),
                "search_time_seconds": t.elapsed,
                "db_type": self.vector_store_manager.db_type,
            }

            logger.info(
                f"Search completed: {len(formatted_results)} results "
                f"in {format_duration(t.elapsed)}"
            )
            return search_output

        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            raise RuntimeError(f"Search failed: {str(e)}")

    def batch_search(
        self,
        queries: List[str],
        top_k: int = None,
    ) -> List[Dict[str, Any]]:
        """
        Execute multiple search queries and return all results.

        Useful for evaluation and analysis tasks where multiple queries
        need to be tested against the same vector store.

        Args:
            queries: List of query strings to search.
            top_k: Number of results per query.

        Returns:
            List of search result dictionaries (one per query).
        """
        results = []
        for query in queries:
            try:
                result = self.search(query=query, top_k=top_k)
                results.append(result)
            except Exception as e:
                logger.error(f"Batch search failed for query '{query}': {str(e)}")
                results.append({
                    "query": query,
                    "top_k": top_k,
                    "results": [],
                    "total_results": 0,
                    "search_time": "N/A",
                    "error": str(e),
                })

        logger.info(f"Batch search completed: {len(queries)} queries processed")
        return results

    def compare_results(
        self,
        query: str,
        results_a: Dict[str, Any],
        results_b: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Compare search results from two different configurations.

        Useful for comparing results across different embedding models
        or vector database types.

        Args:
            query: The query that was searched.
            results_a: Results from configuration A.
            results_b: Results from configuration B.

        Returns:
            Dictionary with comparison metrics and analysis.
        """
        sources_a = set(
            r["source"] for r in results_a.get("results", [])
        )
        sources_b = set(
            r["source"] for r in results_b.get("results", [])
        )

        overlap = sources_a & sources_b
        only_a = sources_a - sources_b
        only_b = sources_b - sources_a

        # Compute overlap percentage
        total_unique = len(sources_a | sources_b)
        overlap_pct = (len(overlap) / total_unique * 100) if total_unique > 0 else 0

        return {
            "query": query,
            "config_a": results_a.get("db_type", "A"),
            "config_b": results_b.get("db_type", "B"),
            "overlap_count": len(overlap),
            "overlap_sources": list(overlap),
            "only_in_a": list(only_a),
            "only_in_b": list(only_b),
            "overlap_percentage": round(overlap_pct, 1),
            "time_a": results_a.get("search_time", "N/A"),
            "time_b": results_b.get("search_time", "N/A"),
        }
