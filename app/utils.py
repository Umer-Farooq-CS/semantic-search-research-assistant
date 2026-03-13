"""
==============================================================================
File: app/utils.py
Project: Semantic Search Module - AI Research Assistant
Course: CS-4015 Agentic AI | Homework 1, Phase 1
Author: Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
==============================================================================

Description:
    Utility functions and helpers for the Semantic Search application.
    Provides common operations used across all modules including:
    - File size formatting
    - Logging configuration
    - Streamlit session state management
    - Text truncation and display helpers
    - Timing utilities for performance measurement

Linked Files:
    - app/config.py     : Imports PATHS and configuration constants
    - app/gui.py        : Uses display helpers and session state utilities
    - app/main.py       : Uses logging setup and session state initialization
    - app/data_loader.py : Uses file size formatting
==============================================================================
"""

import logging
import time
from pathlib import Path
from typing import Any, Optional

import streamlit as st

from app.config import APP_CONFIG, PATHS


# ============================================================================
# Logging Configuration
# ============================================================================

def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """
    Configure and return the application logger.

    Args:
        level: Logging level (default: INFO).

    Returns:
        Configured logger instance for the application.
    """
    logger = logging.getLogger("semantic_search")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = setup_logging()


# ============================================================================
# File Size Formatting
# ============================================================================

def format_file_size(size_bytes: int) -> str:
    """
    Convert a file size in bytes to a human-readable string.

    Args:
        size_bytes: Size in bytes.

    Returns:
        Formatted string (e.g., '1.23 MB', '456 KB', '78 B').
    """
    if size_bytes < 0:
        return "0 B"

    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(size_bytes)

    for unit in units:
        if size < 1024.0:
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.2f} {unit}"
        size /= 1024.0

    return f"{size:.2f} PB"


# ============================================================================
# Text Utilities
# ============================================================================

def truncate_text(text: str, max_length: int = 300, suffix: str = "...") -> str:
    """
    Truncate text to a maximum length, adding a suffix if truncated.

    Args:
        text: The input text to truncate.
        max_length: Maximum number of characters to keep.
        suffix: String to append when text is truncated.

    Returns:
        Truncated text with suffix if it exceeded max_length.
    """
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)].rstrip() + suffix


def clean_text(text: str) -> str:
    """
    Clean and normalize text content by removing excess whitespace.

    Args:
        text: Raw text to clean.

    Returns:
        Cleaned text with normalized whitespace.
    """
    # Replace multiple newlines with double newline
    import re
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Replace multiple spaces with single space
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()


# ============================================================================
# Streamlit Session State Helpers
# ============================================================================

def init_session_state() -> None:
    """
    Initialize all required Streamlit session state variables.
    Called once at application startup. Sets default values for all
    state variables used throughout the GUI.
    """
    defaults = {
        # Data state
        "documents": [],
        "document_chunks": [],
        "dataset_stats": None,
        "uploaded_files_info": [],

        # Embedding state
        "embedding_model_id": None,
        "embeddings_generated": False,
        "embedding_time": 0.0,

        # Vector store state
        "vector_db_type": None,
        "vector_store": None,
        "vector_store_ready": False,
        "vector_store_doc_count": 0,

        # Search state
        "search_results": [],
        "search_query": "",
        "search_top_k": 5,

        # Analysis state
        "analysis_results": [],
        "analysis_queries": [],

        # Status tracking
        "current_step": "data",
        "status_message": "",
        "error_message": "",
    }

    for key, default_value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value


def update_session_state(key: str, value: Any) -> None:
    """
    Safely update a Streamlit session state variable.

    Args:
        key: The session state key to update.
        value: The new value to set.
    """
    st.session_state[key] = value


def get_session_state(key: str, default: Any = None) -> Any:
    """
    Safely retrieve a Streamlit session state variable.

    Args:
        key: The session state key to retrieve.
        default: Default value if key does not exist.

    Returns:
        The value from session state, or the default.
    """
    return st.session_state.get(key, default)


def reset_pipeline_state() -> None:
    """
    Reset all pipeline-related session state variables.
    Called when the user changes data, model, or vector DB selection
    to ensure a clean pipeline re-run.
    """
    keys_to_reset = [
        "document_chunks",
        "embedding_model_id",
        "embeddings_generated",
        "embedding_time",
        "vector_store",
        "vector_store_ready",
        "vector_store_doc_count",
        "search_results",
        "analysis_results",
    ]
    for key in keys_to_reset:
        if key in st.session_state:
            if isinstance(st.session_state[key], list):
                st.session_state[key] = []
            elif isinstance(st.session_state[key], bool):
                st.session_state[key] = False
            elif isinstance(st.session_state[key], (int, float)):
                st.session_state[key] = 0
            else:
                st.session_state[key] = None


# ============================================================================
# Timing Utilities
# ============================================================================

class Timer:
    """
    Simple context manager for timing code execution.

    Usage:
        with Timer() as t:
            # some operation
        print(f"Took {t.elapsed:.2f} seconds")
    """

    def __init__(self):
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, *args):
        self.end_time = time.time()
        self.elapsed = self.end_time - self.start_time


def format_duration(seconds: float) -> str:
    """
    Format a duration in seconds to a human-readable string.

    Args:
        seconds: Duration in seconds.

    Returns:
        Formatted string (e.g., '1.23s', '2m 15s', '1h 30m').
    """
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.0f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"
