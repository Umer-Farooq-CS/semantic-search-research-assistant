# Vector Store Documentation

> **Project:** Semantic Search Module - AI Research Assistant
> **Course:** CS-4015 Agentic AI | Homework 1, Phase 1
> **Author:** Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
> **University:** National University of Computer & Emerging Sciences (FAST-NUCES)

---

## Overview

This document describes the vector database system used in the Semantic Search Module. The system supports two vector databases -- **FAISS** and **ChromaDB** -- both integrated through LangChain's unified vector store API. The `Vector_Store/` directory stores the persisted vector indices.

## Related Files

| File | Role |
|------|------|
| `app/vector_store_manager.py` | Vector store creation, persistence, and search |
| `app/config.py` | Vector DB options, storage paths, defaults |
| `app/gui.py` | Configuration tab (DB selection UI) |
| `app/retrieval.py` | Uses vector store for similarity queries |
| `Vector_Store/` | Storage directory for vector indices |

## Supported Vector Databases

### FAISS (Facebook AI Similarity Search)

| Property | Detail |
|----------|--------|
| **Full Name** | Facebook AI Similarity Search |
| **Developer** | Meta AI Research |
| **Storage** | Local file system (.faiss + .pkl files) |
| **Search Method** | L2 (Euclidean) distance by default |
| **Persistence** | Manual save/load via LangChain |

**Advantages:**
- Very fast similarity search, even at scale
- Memory efficient with optimized indexing
- Battle-tested in production systems worldwide

**Limitations:**
- No built-in metadata filtering
- Manual persistence (must explicitly save/load)
- In-memory only (no server mode)

**LangChain Integration:**
```python
from langchain_community.vectorstores import FAISS

vector_store = FAISS.from_documents(documents, embeddings)
vector_store.save_local("Vector_Store/faiss_index/")
```

**Storage Files:**
- `index.faiss` - The FAISS index with all vectors
- `index.pkl` - Python pickle with document metadata
- `metadata.json` - Custom metadata (model, doc count, creation time)

### ChromaDB

| Property | Detail |
|----------|--------|
| **Full Name** | ChromaDB |
| **Developer** | Chroma Inc. |
| **Storage** | SQLite-backed persistent storage |
| **Search Method** | Cosine similarity by default |
| **Persistence** | Automatic with persist_directory |

**Advantages:**
- Built-in persistence (auto-saves)
- Rich metadata filtering capabilities
- Easy-to-use API with collection management

**Limitations:**
- Slower than FAISS for large datasets
- Higher memory usage
- SQLite backend limits concurrent writes

**LangChain Integration:**
```python
from langchain_chroma import Chroma

vector_store = Chroma.from_documents(
    documents, embeddings,
    collection_name="semantic_search",
    persist_directory="Vector_Store/chroma_db/"
)
```

## How Vector Search Works

1. **Indexing Phase:**
   - Document chunks are passed to the embedding model
   - Each chunk becomes a dense vector (e.g., 384 dimensions)
   - Vectors are stored in the chosen database along with metadata

2. **Query Phase:**
   - The user's query text is embedded using the same model
   - The vector database finds the k nearest vectors to the query vector
   - Results are returned ranked by similarity (distance)

3. **Score Interpretation:**
   - **FAISS (L2 distance)**: Lower score = more similar. 0.0 = exact match.
   - **ChromaDB (cosine distance)**: Lower score = more similar. 0.0 = identical.
   - The system converts these to relevance percentages for display.

## Comparison

| Feature | FAISS | ChromaDB |
|---------|-------|----------|
| Speed | Very Fast | Moderate |
| Persistence | Manual | Automatic |
| Metadata Filtering | Limited | Full Support |
| Memory Usage | Low | Moderate |
| Setup Complexity | Simple | Simple |
| Best For | Large datasets, speed-critical | Rich queries, easy persistence |

## Directory Structure

```
Vector_Store/
├── README.md           # This documentation file
├── faiss_index/        # FAISS storage (created at runtime)
│   ├── index.faiss     # FAISS vector index
│   ├── index.pkl       # Document metadata pickle
│   └── metadata.json   # Store metadata
└── chroma_db/          # ChromaDB storage (created at runtime)
    └── chroma.sqlite3  # SQLite database with vectors and metadata
```

---

*Author: Umer Farooq (22I-0891) | CS-4015 Agentic AI | FAST-NUCES*
