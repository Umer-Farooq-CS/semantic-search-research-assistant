# Installation & Setup Guide

> **Project:** Semantic Search Module - AI Research Assistant
> **Course:** CS-4015 Agentic AI | Homework 1, Phase 1
> **Author:** Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
> **University:** National University of Computer & Emerging Sciences (FAST-NUCES)

---

## Prerequisites

Before setting up the project, ensure you have the following installed:

- **Python 3.10 or higher** - [Download Python](https://python.org/downloads/)
- **pip** - Python package manager (included with Python)
- **Git** - For cloning the repository
- **Internet connection** - Required for downloading embedding models on first use

### Verify Python Installation

```bash
python --version
# Should output: Python 3.10.x or higher

pip --version
# Should output: pip 23.x or higher
```

## Installation Steps

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd hw1-phase-1-semantic-search-module-i220467-main
```

### Step 2: Create Virtual Environment (Recommended)

Using a virtual environment keeps dependencies isolated from your system Python.

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs all required packages including:
- Streamlit (GUI framework)
- LangChain ecosystem (document processing, vector stores)
- Sentence Transformers (embedding models)
- FAISS and ChromaDB (vector databases)
- PyPDF and python-docx (document format support)

### Step 4: Run the Application

```bash
streamlit run app/main.py
```

The application will start and open in your default browser at `http://localhost:8501`.

## Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` | Ensure virtual environment is activated and run `pip install -r requirements.txt` |
| FAISS import error | Install `faiss-cpu` specifically: `pip install faiss-cpu` |
| Chroma import error | Install `chromadb` and `langchain-chroma`: `pip install chromadb langchain-chroma` |
| PyTorch CUDA errors | Install CPU-only PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| Streamlit port in use | Run with custom port: `streamlit run app/main.py --server.port 8502` |
| Model download slow | First download may take time depending on model size and internet speed |

### Disk Space

Embedding models are downloaded on first use and cached locally:
- `all-MiniLM-L6-v2`: ~80 MB
- `all-mpnet-base-v2`: ~420 MB
- `all-distilroberta-v1`: ~290 MB

Ensure you have at least **1 GB** of free disk space for models and vector stores.

## Project Directory Structure After Setup

```
project_root/
├── venv/                  # Virtual environment (git-ignored)
├── app/                   # Application source code
├── data/
│   └── uploads/           # Created at runtime for uploaded files
├── embeddings/
│   └── cache/             # Created at runtime for model cache
├── Vector_Store/
│   ├── faiss_index/       # Created when using FAISS
│   └── chroma_db/         # Created when using Chroma
├── experiments/
│   └── results/           # Created for experiment outputs
└── docs/                  # Documentation
```

All runtime directories (`uploads/`, `cache/`, `faiss_index/`, `chroma_db/`, `results/`) are created automatically when the application starts.

---

*Author: Umer Farooq (22I-0891) | CS-4015 Agentic AI | FAST-NUCES*
