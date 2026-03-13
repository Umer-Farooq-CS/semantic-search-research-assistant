# Experiments & Analysis Documentation

> **Project:** Semantic Search Module - AI Research Assistant
> **Course:** CS-4015 Agentic AI | Homework 1, Phase 1
> **Author:** Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
> **University:** National University of Computer & Emerging Sciences (FAST-NUCES)

---

## Overview

This document describes the experimentation and analysis capabilities of the Semantic Search Module. The Analysis tab in the GUI provides tools for evaluating retrieval quality across different queries, datasets, and embedding models.

## Related Files

| File | Role |
|------|------|
| `app/retrieval.py` | Search engine with batch query and comparison support |
| `app/gui.py` | Analysis tab (batch evaluation UI) |
| `app/config.py` | Retrieval configuration defaults |
| `experiments/` | Directory for experiment outputs and reports |
| `experiments/report/` | Report templates |

## Evaluation Methodology

### Task 4: Retrieval Evaluation and Analysis

Per the assignment specification, the system must be tested with:
- **Multiple queries** - Various academic questions and topics
- **Different datasets** - Different collections of academic documents
- **Different embedding models** - Comparing model quality and performance

### How to Run Experiments

1. **Upload a dataset** in the Data Selection tab
2. **Configure and build** the vector store in the Configuration tab
3. **Navigate to the Analysis tab**
4. **Enter test queries** (one per line) in the text area
5. **Set top-k** for the number of results per query
6. **Click "Run Analysis"** to execute all queries

### Metrics Computed

| Metric | Description |
|--------|-------------|
| **Relevance Score** | Normalized similarity percentage (0-100%) |
| **Average Relevance** | Mean relevance across all results and queries |
| **Max/Min Relevance** | Highest and lowest relevance scores observed |
| **Results per Query** | Number of results returned for each query |
| **Search Time** | Time taken for each query |
| **Source Frequency** | How often each document appears in results |

### Comparing Models

To compare different embedding models:

1. Run the full pipeline with **Model A** (e.g., all-MiniLM-L6-v2)
2. Record the analysis results (screenshots or notes)
3. Go back to Configuration, select **Model B** (e.g., all-mpnet-base-v2)
4. Rebuild the vector store and re-run the same queries
5. Compare relevance scores, search times, and result ordering

### Comparing Vector Databases

Similarly, compare FAISS vs ChromaDB:

1. Run with **FAISS**, record results
2. Switch to **ChromaDB**, rebuild, re-run same queries
3. Compare performance and result quality

## Suggested Test Queries

For academic document datasets, consider queries like:
- "What is machine learning?"
- "Explain supervised vs unsupervised learning"
- "How does gradient descent work?"
- "What are the applications of artificial intelligence?"
- "Describe the difference between classification and regression"
- "What is natural language processing?"
- "How do neural networks learn?"
- "What is reinforcement learning?"

## Directory Structure

```
experiments/
├── README.md                    # This documentation file
├── report/
│   └── report_template.md      # Template for the evaluation report
└── results/                    # Created at runtime for experiment outputs
```

## Observations to Document

When writing the report (Task 4), document:

1. **Which models performed best** for your dataset and queries
2. **Speed vs quality tradeoffs** between smaller and larger models
3. **FAISS vs ChromaDB differences** in result quality and performance
4. **Effect of chunk size** on retrieval precision
5. **Query types** that work well vs those that don't
6. **Edge cases** or failure modes observed

---

*Author: Umer Farooq (22I-0891) | CS-4015 Agentic AI | FAST-NUCES*
