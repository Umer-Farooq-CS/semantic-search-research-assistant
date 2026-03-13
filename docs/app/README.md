# Application Modules Documentation

> **Project:** Semantic Search Module - AI Research Assistant
> **Course:** CS-4015 Agentic AI | Homework 1, Phase 1
> **Author:** Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
> **University:** National University of Computer & Emerging Sciences (FAST-NUCES)

---

## Overview

The `app/` directory contains all Python source code for the Semantic Search Module. The codebase is organized into focused, single-responsibility modules that work together through the Streamlit GUI.

## Module Summary

| Module | Purpose | Key Classes/Functions |
|--------|---------|----------------------|
| `main.py` | Application entry point | `main()` |
| `gui.py` | Streamlit GUI (4 tabs) | `render_gui()`, `render_*_tab()` |
| `config.py` | Configuration constants | `APP_CONFIG`, `EMBEDDING_MODELS`, `PATHS` |
| `data_loader.py` | Document loading & chunking | `load_multiple_files()`, `chunk_documents()` |
| `embeddings_manager.py` | Embedding model management | `EmbeddingsManager` class |
| `vector_store_manager.py` | Vector store operations | `VectorStoreManager` class |
| `retrieval.py` | Semantic search engine | `SemanticSearchEngine` class |
| `utils.py` | Utility functions | `Timer`, `init_session_state()`, formatters |

## Module Details

### `main.py` - Entry Point

**Purpose:** Streamlit application entry point. Configures the page, initializes session state, and renders the GUI.

**Run command:** `streamlit run app/main.py`

**Dependencies:** `gui.py`, `config.py`, `utils.py`

**Key Function:**
- `main()` - Sets up page config, calls `init_session_state()`, renders `render_gui()`

---

### `gui.py` - GUI Components

**Purpose:** Implements the complete Streamlit user interface with four functional tabs.

**Dependencies:** All other modules

**Key Functions:**
- `render_gui()` - Main renderer that creates tabs and sidebar
- `render_sidebar()` - Pipeline status and configuration display
- `render_data_selection_tab()` - File upload, stats, chunking config
- `render_configuration_tab()` - Model selection, vector DB, embedding generation
- `render_search_tab()` - Query input, top-k, result display
- `render_analysis_tab()` - Batch queries, evaluation metrics

**Tab Descriptions:**

| Tab | Purpose | Inputs | Outputs |
|-----|---------|--------|---------|
| Data Selection | Upload and process documents | Files (.txt/.pdf/.docx/.md) | Document chunks, stats |
| Configuration | Set up embedding pipeline | Model choice, DB choice | Built vector store |
| Semantic Search | Query the document index | Query text, top-k | Ranked results |
| Analysis | Evaluate retrieval quality | Multiple queries | Aggregate metrics |

---

### `config.py` - Configuration

**Purpose:** Centralized configuration constants used across all modules.

**Dependencies:** None (other modules depend on this)

**Key Constants:**
- `AUTHOR_INFO` - Student details (name, roll number, section, email)
- `APP_CONFIG` - Application metadata (title, version, layout)
- `PATHS` - All directory paths (data, embeddings, vector stores)
- `EMBEDDING_MODELS` - Dictionary of 5 preset HuggingFace models with metadata
- `VECTOR_DB_OPTIONS` - FAISS and Chroma configuration details
- `CHUNKING_CONFIG` - Default chunk size, overlap, and separators
- `RETRIEVAL_CONFIG` - Default top-k and score thresholds

**Key Functions:**
- `ensure_directories()` - Creates all required directories
- `get_model_display_name()` - Formats model ID for display
- `get_all_model_display_options()` - Returns model dropdown options

---

### `data_loader.py` - Document Loading

**Purpose:** Handles loading documents from uploaded files and splitting them into chunks.

**Dependencies:** `config.py`, `utils.py`

**Supported Formats:**
- `.txt` - Plain text (direct read)
- `.pdf` - PDF documents (via PyPDF)
- `.docx` - Word documents (via docx2txt)
- `.md` - Markdown files (treated as plain text)

**Key Functions:**
- `load_uploaded_file(uploaded_file)` - Processes a single Streamlit UploadedFile
- `load_multiple_files(uploaded_files)` - Batch processes multiple files
- `chunk_documents(documents, chunk_size, chunk_overlap)` - Splits documents using LangChain's RecursiveCharacterTextSplitter
- `compute_dataset_stats(documents)` - Returns document count, sizes, word counts, type distribution

**Chunking Strategy:**
Uses LangChain's `RecursiveCharacterTextSplitter` which splits text at natural boundaries in this order: double newlines, single newlines, periods, spaces, and finally characters. This preserves semantic coherence within chunks.

---

### `embeddings_manager.py` - Embedding Models

**Purpose:** Manages HuggingFace embedding model lifecycle.

**Dependencies:** `config.py`, `utils.py`

**Key Class: `EmbeddingsManager`**
- `initialize_model(model_id, device, normalize_embeddings)` - Downloads and loads a HuggingFace model
- `get_embeddings()` - Returns the LangChain HuggingFaceEmbeddings instance
- `embed_query(text)` - Embeds a single query string
- `embed_documents(texts)` - Embeds a list of document texts
- `get_model_info()` - Returns model metadata
- `reset()` - Releases the model from memory

**Model Cache:** Models are cached in `embeddings/cache/` to avoid re-downloading.

---

### `vector_store_manager.py` - Vector Storage

**Purpose:** Unified interface for FAISS and ChromaDB vector stores.

**Dependencies:** `config.py`, `utils.py`

**Key Class: `VectorStoreManager`**
- `__init__(db_type)` - Initialize with 'FAISS' or 'Chroma'
- `create_vector_store(documents, embeddings)` - Build index from document chunks
- `similarity_search(query, k)` - Search with relevance scores
- `save_vector_store(save_path)` - Persist index to disk
- `load_vector_store(embeddings, load_path)` - Load saved index
- `get_store_info()` - Return store metadata
- `reset()` - Clear all stored data

**Storage Locations:**
- FAISS: `Vector_Store/faiss_index/` (`.faiss` + `.pkl` files)
- Chroma: `Vector_Store/chroma_db/` (SQLite database)

---

### `retrieval.py` - Search Engine

**Purpose:** High-level semantic search with result formatting.

**Dependencies:** `config.py`, `utils.py`, `vector_store_manager.py`

**Key Class: `SemanticSearchEngine`**
- `search(query, top_k)` - Single query search with formatted results
- `batch_search(queries, top_k)` - Multiple query execution for analysis
- `compare_results(query, results_a, results_b)` - Cross-configuration comparison

**Result Format:** Each result includes rank, content, preview, raw score, relevance percentage, source file, chunk index, and full metadata.

---

### `utils.py` - Utilities

**Purpose:** Shared helper functions and utilities.

**Dependencies:** `config.py`

**Key Functions:**
- `setup_logging()` - Configure application logger
- `format_file_size(size_bytes)` - Human-readable file sizes (e.g., "1.23 MB")
- `truncate_text(text, max_length)` - Text truncation with suffix
- `clean_text(text)` - Normalize whitespace
- `init_session_state()` - Initialize all Streamlit session variables
- `update_session_state(key, value)` - Safely update session state
- `reset_pipeline_state()` - Clear pipeline state for re-runs
- `format_duration(seconds)` - Human-readable durations (e.g., "2.34s")

**Key Class: `Timer`**
- Context manager for measuring code execution time

## Module Dependency Graph

```
main.py
  ├── config.py
  ├── utils.py
  └── gui.py
        ├── config.py
        ├── utils.py
        ├── data_loader.py
        │     ├── config.py
        │     └── utils.py
        ├── embeddings_manager.py
        │     ├── config.py
        │     └── utils.py
        ├── vector_store_manager.py
        │     ├── config.py
        │     └── utils.py
        └── retrieval.py
              ├── config.py
              ├── utils.py
              └── vector_store_manager.py
```

---

*Author: Umer Farooq (22I-0891) | CS-4015 Agentic AI | FAST-NUCES*
