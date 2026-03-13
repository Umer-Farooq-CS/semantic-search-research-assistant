# Data Handling Documentation

> **Project:** Semantic Search Module - AI Research Assistant
> **Course:** CS-4015 Agentic AI | Homework 1, Phase 1
> **Author:** Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
> **University:** National University of Computer & Emerging Sciences (FAST-NUCES)

---

## Overview

This document describes how the Semantic Search Module handles data ingestion, document parsing, text extraction, and chunking. The `data/` directory serves as the storage location for uploaded documents, while `app/data_loader.py` contains the processing logic.

## Related Files

| File | Role |
|------|------|
| `app/data_loader.py` | Core data loading and chunking logic |
| `app/config.py` | File type definitions, chunking defaults, paths |
| `app/gui.py` | Data Selection tab (upload UI, stats display) |
| `data/` | Storage directory for uploaded files |
| `data/uploads/` | Runtime directory for processed uploads |

## Supported File Formats

| Format | Extension | Loader | Library |
|--------|-----------|--------|---------|
| Plain Text | `.txt` | `load_text_file()` | Built-in Python |
| PDF | `.pdf` | `load_pdf_file()` | PyPDF (`pypdf`) |
| Word Document | `.docx` | `load_docx_file()` | docx2txt |
| Markdown | `.md` | `load_markdown_file()` | Built-in Python |

## Data Processing Pipeline

### Step 1: File Upload
Users upload files through Streamlit's `file_uploader` widget. Multiple files can be uploaded simultaneously. No datasets are hard-coded -- all data is provided by the user at runtime.

### Step 2: Text Extraction
Each file is processed by a format-specific loader function:
- **TXT/MD**: Read directly with UTF-8 encoding
- **PDF**: Pages extracted and concatenated using PyPDF's `PdfReader`
- **DOCX**: Text extracted using docx2txt's `process()` function

### Step 3: Text Cleaning
Extracted text is cleaned by:
- Removing excessive whitespace (3+ newlines reduced to 2)
- Collapsing multiple spaces to single spaces
- Stripping leading/trailing whitespace

### Step 4: Document Creation
Each file becomes a LangChain `Document` object with metadata:
- `source` - Original filename
- `file_type` - File extension
- `file_size` - Size in bytes
- `char_count` - Character count after cleaning
- `word_count` - Word count

### Step 5: Text Chunking
Documents are split into chunks using LangChain's `RecursiveCharacterTextSplitter`:

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| `chunk_size` | 500 | 100-2000 | Maximum characters per chunk |
| `chunk_overlap` | 50 | 0-500 | Characters overlapping between chunks |
| `separators` | `["\n\n", "\n", ". ", " ", ""]` | Fixed | Split priority order |

The splitter tries to break at the highest-priority separator first (paragraphs), falling back to lower-priority separators (sentences, words, characters) as needed.

### Step 6: Statistics
After loading, dataset statistics are computed:
- Total document count
- Total size (formatted)
- Total word count
- Average document length
- File type distribution
- Per-document details table

## Minimum Requirements

Per the assignment specification:
- **Minimum 10-15 text documents** should be uploaded
- Documents should be **academic in nature** (lecture notes, research summaries, course materials, policies, FAQs)
- **No dataset is hard-coded** in the backend

## Directory Structure

```
data/
├── README.md       # This documentation file
└── uploads/        # Created at runtime for temporary file storage
```

The `uploads/` directory is created automatically when the application starts. Uploaded files are temporarily saved here for processing and then removed after text extraction.

---

*Author: Umer Farooq (22I-0891) | CS-4015 Agentic AI | FAST-NUCES*
