"""
==============================================================================
File: app/__init__.py
Project: Semantic Search Module - AI Research Assistant
Course: CS-4015 Agentic AI | Homework 1, Phase 1
Author: Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
==============================================================================

Description:
    Package initializer for the Semantic Search Module application.
    This file marks the `app/` directory as a Python package and exposes
    the main module components for convenient imports.

Modules in this package:
    - config.py             : Application configuration and constants
    - data_loader.py        : Document loading, parsing, and chunking
    - embeddings_manager.py : HuggingFace embedding model management
    - vector_store_manager.py : FAISS/Chroma vector store operations
    - retrieval.py          : Semantic similarity search and retrieval
    - utils.py              : Utility functions and helpers
    - gui.py                : Streamlit GUI components and layout
    - main.py               : Application entry point
==============================================================================
"""

__version__ = "1.0.0"
__author__ = "Umer Farooq"
__roll_number__ = "22I-0891"
__email__ = "i220891@nu.edu.pk"
