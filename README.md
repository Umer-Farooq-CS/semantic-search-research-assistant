# Semantic Search Module - AI Research Assistant

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B.svg)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-0.2+-green.svg)](https://langchain.com)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co)
[![License](https://img.shields.io/badge/License-Academic%20Use-red.svg)](LICENSE)

**A semantic search engine that retrieves academic documents based on meaning rather than keywords. Built with Streamlit, LangChain, HuggingFace Embeddings, and FAISS/ChromaDB vector stores.**

</div>

---

## Overview

The Semantic Search Module is the **memory system** of an AI Research Assistant, developed as Phase 1 of the CS-4015 Agentic AI course project. Universities are overloaded with study material -- lecture notes, course outlines, research summaries, policies, and FAQs. Students often struggle to find relevant information quickly. This system solves that problem by enabling **semantic search** over academic documents, retrieving content based on meaning rather than keyword matching.

### Key Features

- **GUI-Based Data Selection** - Upload and manage academic documents through an intuitive Streamlit interface
- **Multiple Embedding Models** - Choose from 5+ HuggingFace sentence-transformer models with detailed specs
- **Dual Vector Database Support** - FAISS (Meta AI) and ChromaDB with seamless switching
- **Configurable Retrieval** - Adjustable top-k, chunk size, overlap, and model parameters
- **Retrieval Analysis** - Batch query evaluation with aggregate relevance metrics
- **No Hard-Coding** - All datasets, models, and databases are user-configurable at runtime

### System Architecture

The system follows a modular pipeline architecture with four main stages:

```mermaid
flowchart LR
    Upload[Document Upload] --> Chunk[Text Chunking]
    Chunk --> Embed[Embedding Generation]
    Embed --> Store[Vector Store]
    Store --> Search[Semantic Search]
```

**Core Pipeline:**

1. **Data Ingestion** - Upload .txt, .pdf, .docx, .md files and split into chunks
2. **Embedding Generation** - Encode chunks using HuggingFace sentence-transformers
3. **Vector Storage** - Index embeddings in FAISS or ChromaDB via LangChain
4. **Semantic Retrieval** - Query the index with natural language and get ranked results

## Technology Stack

### Core Technologies
- **Python 3.10+** - Primary development language
- **Streamlit 1.30+** - Web-based GUI framework
- **LangChain 0.2+** - Document loading, chunking, and vector store orchestration
- **HuggingFace Sentence Transformers** - Pre-trained embedding models
- **FAISS** - Facebook AI Similarity Search (high-performance vector search)
- **ChromaDB** - Open-source embedding database with persistence

### Supported Embedding Models
| Model | Dimensions | Speed | Quality | Max Seq Length |
|-------|-----------|-------|---------|---------------|
| all-MiniLM-L6-v2 | 384 | Fast | Good | 256 |
| all-mpnet-base-v2 | 768 | Medium | Excellent | 384 |
| paraphrase-MiniLM-L6-v2 | 384 | Fast | Good | 128 |
| multi-qa-MiniLM-L6-cos-v1 | 384 | Fast | Very Good | 512 |
| all-distilroberta-v1 | 768 | Medium | Very Good | 512 |

## Repository Structure

```
.
├── app/                              # Application source code
│   ├── __init__.py                   # Package initializer
│   ├── main.py                       # Streamlit entry point
│   ├── gui.py                        # GUI components and layout (4 tabs)
│   ├── config.py                     # Central configuration and constants
│   ├── data_loader.py                # Document loading, parsing, chunking
│   ├── embeddings_manager.py         # HuggingFace embedding model management
│   ├── vector_store_manager.py       # FAISS/Chroma vector store operations
│   ├── retrieval.py                  # Semantic search engine
│   └── utils.py                      # Utility functions and helpers
│
├── data/                             # Data storage directory
│   └── README.md                     # Data directory documentation
│
├── embeddings/                       # Embeddings cache and storage
│   └── README.md                     # Embeddings directory documentation
│
├── Vector_Store/                     # Vector database persistence
│   └── README.md                     # Vector store documentation
│
├── experiments/                      # Experiments and evaluation
│   ├── README.md                     # Experiments documentation
│   └── report/                       # Report templates
│       └── report_template.md        # Report template
│
├── docs/                             # Project documentation
│   ├── README.md                     # Documentation index
│   ├── architecture.md               # System architecture details
│   ├── setup.md                      # Detailed installation guide
│   ├── app/
│   │   └── README.md                 # Application modules documentation
│   ├── data/
│   │   └── README.md                 # Data handling documentation
│   ├── embeddings/
│   │   └── README.md                 # Embeddings module documentation
│   ├── vector_store/
│   │   └── README.md                 # Vector store documentation
│   └── experiments/
│       └── README.md                 # Experiments documentation
│
├── .gitignore                        # Git ignore patterns
├── HW1_Phase1_AgenticAI.pdf          # Assignment description
├── mydetails.txt                     # Author details
├── README.md                         # This file
├── requirements.txt                  # Python dependencies
└── sample.md                         # README sample format reference
```

## Quick Start

### Prerequisites

- **Python 3.10+** installed on your system
- **pip** package manager
- **Internet connection** (for downloading embedding models on first use)

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd hw1-phase-1-semantic-search-module-i220467-main
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```bash
   streamlit run app/main.py
   ```

5. **Open your browser** at `http://localhost:8501`

### Usage Guide

#### Step 1: Upload Documents
- Navigate to the **Data Selection** tab
- Upload 10-15+ academic documents (.txt, .pdf, .docx, .md)
- View dataset statistics and configure chunking parameters
- Click **"Split Documents into Chunks"**

#### Step 2: Configure & Build Index
- Go to the **Configuration** tab
- Select an embedding model from the dropdown (or enter a custom HuggingFace model)
- Choose a vector database (FAISS or Chroma)
- Click **"Generate Embeddings & Build Vector Store"**

#### Step 3: Search
- Navigate to the **Semantic Search** tab
- Enter a natural language query
- Adjust the top-k slider for number of results
- Click **"Search"** to retrieve relevant documents

#### Step 4: Analyze
- Go to the **Analysis** tab
- Enter multiple test queries (one per line)
- Run batch analysis to evaluate retrieval quality
- Review aggregate metrics and per-query results

## Deliverables

1. **GUI-based Streamlit application** - Complete semantic search interface
2. **Source code** - Modular Python codebase in `app/` directory
3. **Documentation** - Comprehensive docs in `docs/` directory

## Restrictions

- Datasets are NOT hard-coded -- uploaded dynamically by the user
- Embedding models are NOT hard-coded -- selected from GUI dropdown
- Vector database choice is NOT hard-coded -- selected via radio buttons

## Documentation

- **[Documentation Index](docs/README.md)** - Complete documentation hub
- **[Architecture Guide](docs/architecture.md)** - System design and data flow
- **[Installation Guide](docs/setup.md)** - Detailed setup instructions
- **[Application Modules](docs/app/README.md)** - Source code documentation
- **[Data Handling](docs/data/README.md)** - Data loading and processing
- **[Embeddings](docs/embeddings/README.md)** - Embedding models and generation
- **[Vector Store](docs/vector_store/README.md)** - FAISS and ChromaDB details
- **[Experiments](docs/experiments/README.md)** - Evaluation and analysis

## Author

| Field | Detail |
|-------|--------|
| **Name** | Umer Farooq |
| **Roll Number** | 22I-0891 |
| **Section** | CS-9C |
| **Email** | i220891@nu.edu.pk |
| **Course** | CS-4015 Agentic AI |
| **University** | National University of Computer & Emerging Sciences (FAST-NUCES) |
| **Assignment** | Homework 1 -- Phase 1: Semantic Search Module |

## Academic Integrity

This is an individual assignment. All code and documentation are original work by Umer Farooq (22I-0891). Plagiarism or code sharing will result in disciplinary action as per university policy.

---

<div align="center">

**Semantic Search Module - Phase 1** | CS-4015 Agentic AI | FAST-NUCES

Umer Farooq (22I-0891) | i220891@nu.edu.pk

</div>
