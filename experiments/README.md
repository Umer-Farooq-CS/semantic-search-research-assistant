# Experiments Directory

> **Project:** Semantic Search Module - AI Research Assistant
> **Course:** CS-4015 Agentic AI | Homework 1, Phase 1
> **Author:** Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk

---

## Purpose

This directory contains experiment outputs, evaluation results, and report templates for the Semantic Search Module. The Analysis tab in the GUI produces retrieval evaluation data that can be documented here.

## Structure

```
experiments/
├── README.md                    # This file
├── report/
│   └── report_template.md      # Template for the evaluation report
└── results/                    # Experiment outputs (created at runtime, git-ignored)
```

## What to Experiment With

As specified in Task 4 of the assignment:

1. **Multiple Queries** - Test the system with various academic questions
2. **Different Datasets** - Try different collections of documents
3. **Different Embedding Models** - Compare results across models:
   - all-MiniLM-L6-v2 (fast, good quality)
   - all-mpnet-base-v2 (slower, excellent quality)
   - multi-qa-MiniLM-L6-cos-v1 (QA-optimized)
4. **Different Vector Databases** - Compare FAISS vs ChromaDB
5. **Different Chunk Sizes** - Test how chunk size affects retrieval quality

## Using the Analysis Tab

1. Build the vector store with your chosen configuration
2. Navigate to the **Analysis** tab
3. Enter test queries (one per line)
4. Click **Run Analysis** to evaluate retrieval quality
5. Review per-query results and aggregate metrics

## Related Documentation

- [Experiments Docs](../docs/experiments/README.md) - Detailed experimentation guide
- [Application Modules](../docs/app/README.md) - Source code for the analysis features
