# System Architecture

> **Project:** Semantic Search Module - AI Research Assistant
> **Course:** CS-4015 Agentic AI | Homework 1, Phase 1
> **Author:** Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
> **University:** National University of Computer & Emerging Sciences (FAST-NUCES)

---

## Overview

This document describes the system architecture of the Semantic Search Module, including module responsibilities, data flow, and design decisions.

## High-Level Architecture

The system follows a **modular pipeline architecture** where each module handles a specific stage of the semantic search workflow. The Streamlit GUI acts as the orchestration layer that ties all modules together.

```
┌──────────────────────────────────────────────────────────────────┐
│                     Streamlit GUI (gui.py)                       │
│  ┌──────────┐  ┌──────────────┐  ┌──────────┐  ┌──────────────┐│
│  │   Data   │  │Configuration │  │ Semantic  │  │  Analysis &  ││
│  │Selection │  │  & Embedding │  │  Search   │  │  Evaluation  ││
│  │   Tab    │  │     Tab      │  │   Tab     │  │     Tab      ││
│  └────┬─────┘  └──────┬───────┘  └────┬─────┘  └──────┬───────┘│
└───────┼───────────────┼──────────────┼────────────────┼─────────┘
        │               │              │                │
   ┌────▼─────┐   ┌─────▼──────┐  ┌───▼──────┐   ┌────▼────┐
   │  Data    │   │ Embeddings │  │Retrieval │   │Retrieval│
   │ Loader   │   │  Manager   │  │  Engine  │   │ Engine  │
   │          │   │            │  │          │   │ (batch) │
   └────┬─────┘   └─────┬──────┘  └───┬──────┘   └────┬────┘
        │               │              │                │
        │         ┌─────▼──────┐       │                │
        │         │  Vector    │◄──────┘                │
        │         │   Store    │◄───────────────────────┘
        │         │  Manager   │
        │         └─────┬──────┘
        │               │
   ┌────▼─────┐   ┌─────▼──────┐
   │  data/   │   │Vector_Store│
   │(uploads) │   │  (index)   │
   └──────────┘   └────────────┘
```

## Module Responsibilities

### `app/main.py` - Entry Point
- Configures Streamlit page settings (title, icon, layout)
- Initializes session state for all pipeline variables
- Invokes the main GUI renderer
- Handles application-level errors

### `app/gui.py` - GUI Layer
- Implements four Streamlit tabs (Data, Config, Search, Analysis)
- Orchestrates calls to core modules based on user interactions
- Manages UI state and displays results
- Renders sidebar with pipeline status

### `app/config.py` - Configuration
- Centralizes all constants, paths, and default settings
- Defines available embedding models and vector DB options
- Provides helper functions for model display names
- Ensures directory creation at startup

### `app/data_loader.py` - Data Ingestion
- Loads documents from uploaded files (.txt, .pdf, .docx, .md)
- Extracts text content using format-specific loaders
- Splits documents into chunks using RecursiveCharacterTextSplitter
- Computes dataset statistics for the GUI

### `app/embeddings_manager.py` - Embedding Generation
- Wraps LangChain's HuggingFaceEmbeddings
- Manages model lifecycle (init, generate, reset)
- Supports both preset and custom HuggingFace models
- Tracks model metadata and load times

### `app/vector_store_manager.py` - Vector Storage
- Provides unified API for FAISS and ChromaDB
- Handles vector store creation, persistence, and loading
- Performs similarity search with score retrieval
- Manages store metadata and cleanup

### `app/retrieval.py` - Search Engine
- High-level semantic search interface
- Formats results with relevance scores and metadata
- Supports single queries and batch execution
- Provides cross-configuration comparison

### `app/utils.py` - Utilities
- Session state management for Streamlit
- File size formatting and text truncation
- Logging configuration
- Timer context manager for performance measurement

## Data Flow

### Complete Pipeline Flow

1. **User uploads documents** via the Data Selection tab
2. **DataLoader** processes files, extracts text, creates LangChain Documents
3. **User configures chunking** (size, overlap) and splits documents
4. **User selects** embedding model and vector database in Configuration tab
5. **EmbeddingsManager** initializes the HuggingFace model
6. **VectorStoreManager** creates the index by embedding all chunks and storing them
7. **User enters a query** in the Semantic Search tab
8. **SemanticSearchEngine** encodes the query and searches the vector store
9. **Results** are formatted and displayed with relevance scores

### Storage Layout

```
project_root/
├── data/uploads/          # Temporary uploaded files
├── embeddings/cache/      # HuggingFace model cache
├── Vector_Store/
│   ├── faiss_index/       # FAISS index files (.faiss, .pkl)
│   └── chroma_db/         # ChromaDB SQLite persistence
```

## Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| GUI Framework | Streamlit | Rapid prototyping, beautiful UI, Python-native |
| Embedding Integration | LangChain + HuggingFace | Standard ecosystem, easy model swapping |
| Vector DB Abstraction | LangChain VectorStore API | Unified interface for FAISS and Chroma |
| Text Splitting | RecursiveCharacterTextSplitter | Preserves semantic boundaries |
| Session Management | Streamlit session_state | Stateful pipeline across reruns |

---

*Author: Umer Farooq (22I-0891) | CS-4015 Agentic AI | FAST-NUCES*
