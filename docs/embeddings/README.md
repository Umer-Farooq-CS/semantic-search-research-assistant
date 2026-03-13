# Embeddings Documentation

> **Project:** Semantic Search Module - AI Research Assistant
> **Course:** CS-4015 Agentic AI | Homework 1, Phase 1
> **Author:** Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
> **University:** National University of Computer & Emerging Sciences (FAST-NUCES)

---

## Overview

This document describes the embedding model system used in the Semantic Search Module. Embeddings are dense vector representations of text that capture semantic meaning, enabling similarity-based retrieval rather than keyword matching.

## Related Files

| File | Role |
|------|------|
| `app/embeddings_manager.py` | Embedding model initialization and management |
| `app/config.py` | Model definitions, paths, and defaults |
| `app/gui.py` | Configuration tab (model selection UI) |
| `embeddings/` | Storage directory for model cache |
| `embeddings/cache/` | HuggingFace model download cache |

## How Embeddings Work

1. **Text Input** - A text chunk (e.g., a paragraph from a lecture note) is passed to the model
2. **Tokenization** - The model tokenizes the text into subword tokens
3. **Encoding** - Tokens are processed through transformer layers
4. **Pooling** - Token embeddings are pooled into a single fixed-size vector
5. **Output** - A dense vector (e.g., 384 or 768 dimensions) represents the text's meaning

Two texts with similar meanings will have vectors close together in the embedding space, even if they use different words.

## Available Embedding Models

The system provides 5 preset HuggingFace sentence-transformer models:

### all-MiniLM-L6-v2 (Default)
- **Model ID**: `sentence-transformers/all-MiniLM-L6-v2`
- **Dimensions**: 384
- **Size**: ~80 MB
- **Speed**: Fast
- **Quality**: Good
- **Max Sequence Length**: 256 tokens
- **Best For**: General-purpose semantic search with fast inference

### all-mpnet-base-v2
- **Model ID**: `sentence-transformers/all-mpnet-base-v2`
- **Dimensions**: 768
- **Size**: ~420 MB
- **Speed**: Medium
- **Quality**: Excellent
- **Max Sequence Length**: 384 tokens
- **Best For**: Highest quality results when speed is less critical

### paraphrase-MiniLM-L6-v2
- **Model ID**: `sentence-transformers/paraphrase-MiniLM-L6-v2`
- **Dimensions**: 384
- **Size**: ~80 MB
- **Speed**: Fast
- **Quality**: Good
- **Max Sequence Length**: 128 tokens
- **Best For**: Detecting paraphrases and semantically equivalent text

### multi-qa-MiniLM-L6-cos-v1
- **Model ID**: `sentence-transformers/multi-qa-MiniLM-L6-cos-v1`
- **Dimensions**: 384
- **Size**: ~80 MB
- **Speed**: Fast
- **Quality**: Very Good
- **Max Sequence Length**: 512 tokens
- **Best For**: Question-answering retrieval (trained on 215M QA pairs)

### all-distilroberta-v1
- **Model ID**: `sentence-transformers/all-distilroberta-v1`
- **Dimensions**: 768
- **Size**: ~290 MB
- **Speed**: Medium
- **Quality**: Very Good
- **Max Sequence Length**: 512 tokens
- **Best For**: Robust general-purpose embeddings with longer context

## Custom Models

Users can also enter any valid HuggingFace model identifier in the "Custom Model ID" field. The format should be `organization/model-name` (e.g., `BAAI/bge-small-en-v1.5`).

## Integration with LangChain

The system uses `langchain-huggingface`'s `HuggingFaceEmbeddings` class, which wraps the `sentence-transformers` library:

```python
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
    cache_folder="embeddings/cache/",
)
```

## Caching

Models are downloaded from HuggingFace Hub on first use and cached locally in `embeddings/cache/`. Subsequent uses load from cache for faster startup.

## Directory Structure

```
embeddings/
├── README.md       # This documentation file
└── cache/          # HuggingFace model cache (created at runtime)
    └── models--sentence-transformers--*/  # Cached model files
```

---

*Author: Umer Farooq (22I-0891) | CS-4015 Agentic AI | FAST-NUCES*
