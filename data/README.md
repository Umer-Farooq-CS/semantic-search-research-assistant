# Data Directory

> **Project:** Semantic Search Module - AI Research Assistant
> **Course:** CS-4015 Agentic AI | Homework 1, Phase 1
> **Author:** Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk

---

## Purpose

This directory stores uploaded academic documents used by the Semantic Search Module. Documents are uploaded through the Streamlit GUI at runtime -- **no datasets are hard-coded**.

## Supported File Formats

| Format | Extension | Description |
|--------|-----------|-------------|
| Plain Text | `.txt` | Simple text documents |
| PDF | `.pdf` | PDF documents (text extracted via PyPDF) |
| Word | `.docx` | Microsoft Word documents (text via docx2txt) |
| Markdown | `.md` | Markdown formatted documents |

## Structure

```
data/
├── README.md       # This file
└── uploads/        # Temporary uploaded files (created at runtime, git-ignored)
```

## Notes

- Upload at least **10-15 documents** for meaningful search results
- Documents should be **academic content** (lecture notes, research summaries, course outlines, etc.)
- Uploaded files are processed and then managed by the application
- The `uploads/` subdirectory is git-ignored to keep the repository clean

## Related Documentation

- [Data Handling Docs](../docs/data/README.md) - Detailed data processing documentation
- [Application Modules](../docs/app/README.md) - Source code documentation for `data_loader.py`
