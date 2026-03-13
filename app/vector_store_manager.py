"""
==============================================================================
File: app/vector_store_manager.py
Project: Semantic Search Module - AI Research Assistant
Course: CS-4015 Agentic AI | Homework 1, Phase 1
Author: Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
==============================================================================

Description:
    Vector store management module for the Semantic Search application.
    Provides a unified interface for creating, loading, saving, and querying
    vector databases using either FAISS or ChromaDB through LangChain.

    Supported Vector Databases:
    - FAISS (Facebook AI Similarity Search): High-performance in-memory
      similarity search. Stores index as .faiss + .pkl files on disk.
    - ChromaDB: Persistent embedding database with SQLite backend.
      Supports rich metadata filtering and automatic persistence.

    This module acts as the bridge between the embeddings_manager.py
    (which provides the embedding model) and retrieval.py (which
    performs semantic search queries against the stored vectors).

Linked Files:
    - app/config.py              : Imports PATHS, VECTOR_DB_OPTIONS
    - app/embeddings_manager.py  : Receives embedding model for vector creation
    - app/retrieval.py           : Uses vector store for similarity search
    - app/gui.py                 : Called from Configuration tab for store creation
    - app/utils.py               : Uses logger, Timer for performance tracking
==============================================================================
"""

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import DEFAULT_VECTOR_DB, PATHS, VECTOR_DB_OPTIONS
from app.utils import Timer, format_duration, logger


# ============================================================================
# Vector Store Manager
# ============================================================================

class VectorStoreManager:
    """
    Unified manager for FAISS and ChromaDB vector stores via LangChain.

    Provides a consistent API for creating, persisting, loading, and
    querying vector stores regardless of the underlying database engine.

    Attributes:
        db_type (str): The vector database type ('FAISS' or 'Chroma').
        vector_store: The LangChain vector store instance.
        embeddings: The HuggingFace embeddings model used.
        doc_count (int): Number of documents stored in the vector store.
        is_initialized (bool): Whether the vector store is ready for queries.

    Usage:
        manager = VectorStoreManager(db_type="FAISS")
        manager.create_vector_store(documents, embeddings)
        results = manager.similarity_search("query text", k=5)
    """

    def __init__(self, db_type: str = DEFAULT_VECTOR_DB):
        """
        Initialize the VectorStoreManager.

        Args:
            db_type: The vector database type to use ('FAISS' or 'Chroma').

        Raises:
            ValueError: If db_type is not a supported option.
        """
        if db_type not in VECTOR_DB_OPTIONS:
            raise ValueError(
                f"Unsupported vector database: '{db_type}'. "
                f"Choose from: {list(VECTOR_DB_OPTIONS.keys())}"
            )

        self.db_type: str = db_type
        self.vector_store = None
        self.embeddings: Optional[HuggingFaceEmbeddings] = None
        self.doc_count: int = 0
        self.is_initialized: bool = False
        self._creation_time: float = 0.0
        self._metadata: Dict[str, Any] = {}

        logger.info(f"VectorStoreManager initialized with db_type={db_type}")

    def create_vector_store(
        self,
        documents: List[Document],
        embeddings: HuggingFaceEmbeddings,
        collection_name: str = "semantic_search",
    ) -> bool:
        """
        Create a new vector store from documents and embeddings.

        This method generates embeddings for all document chunks and stores
        them in the selected vector database (FAISS or Chroma).

        Args:
            documents: List of LangChain Document objects to embed and store.
            embeddings: Initialized HuggingFaceEmbeddings instance.
            collection_name: Name for the Chroma collection (ignored for FAISS).

        Returns:
            True if the vector store was created successfully.

        Raises:
            RuntimeError: If vector store creation fails.
        """
        if not documents:
            raise ValueError("No documents provided for vector store creation.")

        self.embeddings = embeddings

        logger.info(
            f"Creating {self.db_type} vector store with {len(documents)} documents..."
        )

        try:
            with Timer() as t:
                if self.db_type == "FAISS":
                    self.vector_store = self._create_faiss(documents, embeddings)
                elif self.db_type == "Chroma":
                    self.vector_store = self._create_chroma(
                        documents, embeddings, collection_name
                    )

            self.doc_count = len(documents)
            self.is_initialized = True
            self._creation_time = t.elapsed

            # Store metadata
            self._metadata = {
                "db_type": self.db_type,
                "doc_count": self.doc_count,
                "creation_time": self._creation_time,
                "collection_name": collection_name,
            }

            logger.info(
                f"Vector store created successfully: {self.db_type}, "
                f"{self.doc_count} documents, "
                f"time: {format_duration(self._creation_time)}"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to create vector store: {str(e)}")
            self.is_initialized = False
            raise RuntimeError(
                f"Failed to create {self.db_type} vector store: {str(e)}"
            )

    def _create_faiss(
        self, documents: List[Document], embeddings: HuggingFaceEmbeddings
    ):
        """
        Create a FAISS vector store from documents.

        Args:
            documents: List of LangChain Document objects.
            embeddings: HuggingFaceEmbeddings instance.

        Returns:
            FAISS vector store instance.
        """
        from langchain_community.vectorstores import FAISS

        vector_store = FAISS.from_documents(
            documents=documents,
            embedding=embeddings,
        )
        return vector_store

    def _create_chroma(
        self,
        documents: List[Document],
        embeddings: HuggingFaceEmbeddings,
        collection_name: str,
    ):
        """
        Create a ChromaDB vector store from documents.

        Args:
            documents: List of LangChain Document objects.
            embeddings: HuggingFaceEmbeddings instance.
            collection_name: Name for the Chroma collection.

        Returns:
            Chroma vector store instance.
        """
        from langchain_chroma import Chroma

        # Clear existing Chroma data to avoid conflicts
        persist_dir = str(PATHS["chroma_store"])
        chroma_path = Path(persist_dir)
        if chroma_path.exists():
            shutil.rmtree(chroma_path)
        chroma_path.mkdir(parents=True, exist_ok=True)

        vector_store = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            collection_name=collection_name,
            persist_directory=persist_dir,
        )
        return vector_store

    def similarity_search(
        self, query: str, k: int = 5
    ) -> List[Tuple[Document, float]]:
        """
        Perform a similarity search against the vector store.

        Args:
            query: The search query text.
            k: Number of top results to return.

        Returns:
            List of (Document, score) tuples, ordered by relevance.
            Lower scores indicate higher similarity for FAISS (L2 distance).
            Higher scores indicate higher similarity for Chroma (cosine).

        Raises:
            RuntimeError: If the vector store is not initialized.
        """
        if not self.is_initialized or self.vector_store is None:
            raise RuntimeError(
                "Vector store is not initialized. "
                "Call create_vector_store() first."
            )

        try:
            results = self.vector_store.similarity_search_with_score(
                query=query, k=k
            )

            logger.info(
                f"Similarity search completed: query='{query[:50]}...', "
                f"k={k}, results={len(results)}"
            )
            return results

        except Exception as e:
            logger.error(f"Similarity search failed: {str(e)}")
            raise RuntimeError(f"Search failed: {str(e)}")

    def similarity_search_simple(
        self, query: str, k: int = 5
    ) -> List[Document]:
        """
        Perform a simple similarity search without scores.

        Args:
            query: The search query text.
            k: Number of top results to return.

        Returns:
            List of Document objects, ordered by relevance.
        """
        if not self.is_initialized or self.vector_store is None:
            raise RuntimeError("Vector store is not initialized.")

        return self.vector_store.similarity_search(query=query, k=k)

    def save_vector_store(self, save_path: Optional[str] = None) -> str:
        """
        Persist the vector store to disk.

        Args:
            save_path: Custom save path. If None, uses default from PATHS.

        Returns:
            The path where the vector store was saved.

        Raises:
            RuntimeError: If the vector store is not initialized.
        """
        if not self.is_initialized or self.vector_store is None:
            raise RuntimeError("No vector store to save.")

        if self.db_type == "FAISS":
            save_dir = save_path or str(PATHS["faiss_store"])
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            self.vector_store.save_local(save_dir)
            # Save metadata
            metadata_path = Path(save_dir) / "metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(self._metadata, f, indent=2, default=str)
            logger.info(f"FAISS index saved to: {save_dir}")
            return save_dir

        elif self.db_type == "Chroma":
            # Chroma auto-persists with persist_directory
            save_dir = save_path or str(PATHS["chroma_store"])
            logger.info(f"Chroma DB persisted at: {save_dir}")
            return save_dir

        return ""

    def load_vector_store(
        self,
        embeddings: HuggingFaceEmbeddings,
        load_path: Optional[str] = None,
        collection_name: str = "semantic_search",
    ) -> bool:
        """
        Load a previously saved vector store from disk.

        Args:
            embeddings: HuggingFaceEmbeddings instance (must match original).
            load_path: Custom load path. If None, uses default from PATHS.
            collection_name: Chroma collection name (for Chroma only).

        Returns:
            True if the vector store was loaded successfully.
        """
        self.embeddings = embeddings

        try:
            if self.db_type == "FAISS":
                from langchain_community.vectorstores import FAISS

                load_dir = load_path or str(PATHS["faiss_store"])
                self.vector_store = FAISS.load_local(
                    load_dir,
                    embeddings,
                    allow_dangerous_deserialization=True,
                )
                # Load metadata
                metadata_path = Path(load_dir) / "metadata.json"
                if metadata_path.exists():
                    with open(metadata_path, "r") as f:
                        self._metadata = json.load(f)
                    self.doc_count = self._metadata.get("doc_count", 0)

            elif self.db_type == "Chroma":
                from langchain_chroma import Chroma

                load_dir = load_path or str(PATHS["chroma_store"])
                self.vector_store = Chroma(
                    persist_directory=load_dir,
                    embedding_function=embeddings,
                    collection_name=collection_name,
                )

            self.is_initialized = True
            logger.info(f"Vector store loaded from: {load_path or 'default path'}")
            return True

        except Exception as e:
            logger.error(f"Failed to load vector store: {str(e)}")
            self.is_initialized = False
            return False

    def get_store_info(self) -> Dict[str, Any]:
        """
        Get information about the current vector store.

        Returns:
            Dictionary with vector store metadata and status.
        """
        db_info = VECTOR_DB_OPTIONS.get(self.db_type, {})
        return {
            "db_type": self.db_type,
            "db_full_name": db_info.get("full_name", self.db_type),
            "description": db_info.get("description", ""),
            "doc_count": self.doc_count,
            "is_initialized": self.is_initialized,
            "creation_time": format_duration(self._creation_time)
            if self._creation_time
            else "N/A",
            "metadata": self._metadata,
        }

    def reset(self) -> None:
        """
        Reset the vector store manager, clearing all stored data.
        """
        logger.info(f"Resetting vector store: {self.db_type}")

        # Clean up Chroma persistent storage
        if self.db_type == "Chroma":
            chroma_path = PATHS["chroma_store"]
            if chroma_path.exists():
                shutil.rmtree(chroma_path)

        self.vector_store = None
        self.embeddings = None
        self.doc_count = 0
        self.is_initialized = False
        self._creation_time = 0.0
        self._metadata = {}
