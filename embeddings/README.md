# Embeddings Directory

> **Project:** Semantic Search Module - AI Research Assistant
> **Course:** CS-4015 Agentic AI | Homework 1, Phase 1
> **Author:** Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk

---

## Purpose

This directory stores the HuggingFace model cache and embedding-related data. When an embedding model is selected and initialized through the GUI, the model files are downloaded from HuggingFace Hub and cached here for faster subsequent loads.

## Structure

```
embeddings/
├── README.md       # This file
└── cache/          # HuggingFace model cache (created at runtime, git-ignored)
    └── models--sentence-transformers--*/  # Cached model files
```

## Available Models

The application supports 5 preset embedding models:

| Model | Dimensions | Size | Speed |
|-------|-----------|------|-------|
| all-MiniLM-L6-v2 | 384 | ~80 MB | Fast |
| all-mpnet-base-v2 | 768 | ~420 MB | Medium |
| paraphrase-MiniLM-L6-v2 | 384 | ~80 MB | Fast |
| multi-qa-MiniLM-L6-cos-v1 | 384 | ~80 MB | Fast |
| all-distilroberta-v1 | 768 | ~290 MB | Medium |

Custom HuggingFace models can also be used via the GUI.

## Notes

- The `cache/` directory is **git-ignored** to avoid committing large model files
- First model load requires an **internet connection** to download from HuggingFace
- Subsequent loads are served from the local cache
- Ensure at least **500 MB** of free disk space for model caching

## Related Documentation

- [Embeddings Docs](../docs/embeddings/README.md) - Detailed embeddings documentation
- [Application Modules](../docs/app/README.md) - Source code documentation for `embeddings_manager.py`
