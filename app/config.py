"""
==============================================================================
File: app/config.py
Project: Semantic Search Module - AI Research Assistant
Course: CS-4015 Agentic AI | Homework 1, Phase 1
Author: Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
==============================================================================

Description:
    Central configuration module for the Semantic Search application.
    Contains all constants, default settings, directory paths, embedding
    model options, vector database options, and application metadata.

    This file is imported by all other modules to ensure consistent
    configuration across the application.

Linked Files:
    - app/main.py               : Uses APP_CONFIG for page setup
    - app/gui.py                : Uses all config sections for UI options
    - app/data_loader.py        : Uses PATHS and CHUNKING_CONFIG
    - app/embeddings_manager.py : Uses EMBEDDING_MODELS
    - app/vector_store_manager.py : Uses VECTOR_DB_OPTIONS and PATHS
    - app/retrieval.py          : Uses RETRIEVAL_CONFIG
    - app/utils.py              : Uses PATHS for directory management
==============================================================================
"""

import os
from pathlib import Path

# ============================================================================
# Project Root Directory
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# ============================================================================
# Author / Student Information
# ============================================================================
AUTHOR_INFO = {
    "name": "Umer Farooq",
    "roll_number": "22I-0891",
    "section": "CS-9C",
    "email": "i220891@nu.edu.pk",
    "course": "CS-4015 Agentic AI",
    "university": "National University of Computer & Emerging Sciences (FAST-NUCES)",
}

# ============================================================================
# Application Metadata
# ============================================================================
APP_CONFIG = {
    "title": "Semantic Search Module",
    "subtitle": "AI Research Assistant - Phase 1",
    "description": (
        "A semantic search engine that retrieves academic documents "
        "based on meaning rather than keywords. Built with Streamlit, "
        "LangChain, and HuggingFace embeddings."
    ),
    "version": "1.0.0",
    "page_icon": "🔍",
    "layout": "wide",
}

# ============================================================================
# Directory Paths
# ============================================================================
PATHS = {
    "data": PROJECT_ROOT / "data",
    "uploads": PROJECT_ROOT / "data" / "uploads",
    "embeddings": PROJECT_ROOT / "embeddings",
    "embeddings_cache": PROJECT_ROOT / "embeddings" / "cache",
    "vector_store": PROJECT_ROOT / "Vector_Store",
    "faiss_store": PROJECT_ROOT / "Vector_Store" / "faiss_index",
    "chroma_store": PROJECT_ROOT / "Vector_Store" / "chroma_db",
    "experiments": PROJECT_ROOT / "experiments",
    "experiment_results": PROJECT_ROOT / "experiments" / "results",
}

# ============================================================================
# Supported File Types for Document Upload
# ============================================================================
SUPPORTED_FILE_TYPES = {
    "txt": "Text File",
    "pdf": "PDF Document",
    "docx": "Word Document",
    "md": "Markdown File",
}

SUPPORTED_EXTENSIONS = list(SUPPORTED_FILE_TYPES.keys())

# ============================================================================
# HuggingFace Embedding Models
# ============================================================================
EMBEDDING_MODELS = {
    "sentence-transformers/all-MiniLM-L6-v2": {
        "name": "all-MiniLM-L6-v2",
        "description": "Fast, lightweight model (80MB). Good balance of speed and quality.",
        "dimensions": 384,
        "max_seq_length": 256,
        "speed": "Fast",
        "quality": "Good",
    },
    "sentence-transformers/all-mpnet-base-v2": {
        "name": "all-mpnet-base-v2",
        "description": "High-quality model (420MB). Best overall quality for semantic search.",
        "dimensions": 768,
        "max_seq_length": 384,
        "speed": "Medium",
        "quality": "Excellent",
    },
    "sentence-transformers/paraphrase-MiniLM-L6-v2": {
        "name": "paraphrase-MiniLM-L6-v2",
        "description": "Optimized for paraphrase detection (80MB). Good for similar text matching.",
        "dimensions": 384,
        "max_seq_length": 128,
        "speed": "Fast",
        "quality": "Good",
    },
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1": {
        "name": "multi-qa-MiniLM-L6-cos-v1",
        "description": "Trained on 215M QA pairs (80MB). Best for question-answering retrieval.",
        "dimensions": 384,
        "max_seq_length": 512,
        "speed": "Fast",
        "quality": "Very Good",
    },
    "sentence-transformers/all-distilroberta-v1": {
        "name": "all-distilroberta-v1",
        "description": "DistilRoBERTa-based model (290MB). Robust general-purpose embeddings.",
        "dimensions": 768,
        "max_seq_length": 512,
        "speed": "Medium",
        "quality": "Very Good",
    },
}

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ============================================================================
# Vector Database Options
# ============================================================================
VECTOR_DB_OPTIONS = {
    "FAISS": {
        "name": "FAISS",
        "full_name": "Facebook AI Similarity Search",
        "description": "High-performance similarity search library by Meta AI. "
                       "Best for large-scale, in-memory vector search.",
        "persistence": "Local file system (pickle + faiss index)",
        "pros": ["Very fast search", "Memory efficient", "Battle-tested at scale"],
        "cons": ["No built-in metadata filtering", "Manual persistence"],
    },
    "Chroma": {
        "name": "Chroma",
        "full_name": "ChromaDB",
        "description": "Open-source embedding database with built-in persistence. "
                       "Easy to use with rich metadata support.",
        "persistence": "SQLite-backed persistent storage",
        "pros": ["Built-in persistence", "Metadata filtering", "Easy API"],
        "cons": ["Slower than FAISS for large datasets", "Higher memory usage"],
    },
}

DEFAULT_VECTOR_DB = "FAISS"

# ============================================================================
# Text Chunking Configuration
# ============================================================================
CHUNKING_CONFIG = {
    "default_chunk_size": 500,
    "default_chunk_overlap": 50,
    "min_chunk_size": 100,
    "max_chunk_size": 2000,
    "min_chunk_overlap": 0,
    "max_chunk_overlap": 500,
    "separators": ["\n\n", "\n", ". ", " ", ""],
}

# ============================================================================
# Retrieval Configuration
# ============================================================================
RETRIEVAL_CONFIG = {
    "default_top_k": 5,
    "min_top_k": 1,
    "max_top_k": 20,
    "score_threshold": 0.0,
}

# ============================================================================
# UI Theme and Display Settings
# ============================================================================
UI_CONFIG = {
    "max_preview_length": 300,
    "results_per_page": 10,
    "sidebar_width": 300,
    "score_decimal_places": 4,
}


def ensure_directories() -> None:
    """
    Create all required project directories if they do not exist.
    Called at application startup to ensure the file system is ready.
    """
    for path_name, path_value in PATHS.items():
        path_value.mkdir(parents=True, exist_ok=True)


def get_model_display_name(model_id: str) -> str:
    """
    Get a human-readable display name for an embedding model.

    Args:
        model_id: The HuggingFace model identifier.

    Returns:
        A formatted display string with model name and key info.
    """
    if model_id in EMBEDDING_MODELS:
        info = EMBEDDING_MODELS[model_id]
        return f"{info['name']} ({info['dimensions']}d, {info['speed']})"
    return model_id


def get_all_model_display_options() -> dict:
    """
    Get a mapping of display names to model IDs for use in dropdowns.

    Returns:
        Dictionary mapping display_name -> model_id.
    """
    return {
        get_model_display_name(model_id): model_id
        for model_id in EMBEDDING_MODELS
    }
