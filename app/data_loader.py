"""
==============================================================================
File: app/data_loader.py
Project: Semantic Search Module - AI Research Assistant
Course: CS-4015 Agentic AI | Homework 1, Phase 1
Author: Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
==============================================================================

Description:
    Document loading and processing module for the Semantic Search application.
    Handles loading text documents from uploaded files, extracting text content,
    and splitting documents into manageable chunks for embedding generation.

    Supported file formats:
    - .txt  (Plain text files)
    - .pdf  (PDF documents via PyPDF)
    - .docx (Word documents via docx2txt)
    - .md   (Markdown files)

    Uses LangChain's RecursiveCharacterTextSplitter for intelligent text
    chunking that preserves semantic boundaries (paragraphs, sentences).

Linked Files:
    - app/config.py  : Imports PATHS, SUPPORTED_FILE_TYPES, CHUNKING_CONFIG
    - app/utils.py   : Uses format_file_size, logger, clean_text
    - app/gui.py     : Called from the Data Selection tab for file processing
    - app/embeddings_manager.py : Chunks produced here are consumed for embedding
==============================================================================
"""

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    # Newer LangChain versions (0.2+) move text splitters to a separate package
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ModuleNotFoundError:  # Fallback for older LangChain versions
    from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.config import CHUNKING_CONFIG, PATHS, SUPPORTED_EXTENSIONS
from app.utils import clean_text, format_file_size, logger


# ============================================================================
# File Loading Functions
# ============================================================================

def load_text_file(file_path: str) -> str:
    """
    Load and return the content of a plain text file.

    Args:
        file_path: Path to the .txt file.

    Returns:
        The text content of the file.

    Raises:
        FileNotFoundError: If the file does not exist.
        UnicodeDecodeError: If the file encoding is not supported.
    """
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def load_pdf_file(file_path: str) -> str:
    """
    Load and return the text content of a PDF file.

    Args:
        file_path: Path to the .pdf file.

    Returns:
        Concatenated text content from all PDF pages.
    """
    try:
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        text_parts = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
        return "\n\n".join(text_parts)
    except ImportError:
        logger.error("pypdf is not installed. Install it with: pip install pypdf")
        raise ImportError("pypdf is required for PDF support. Run: pip install pypdf")


def load_docx_file(file_path: str) -> str:
    """
    Load and return the text content of a DOCX file.

    Args:
        file_path: Path to the .docx file.

    Returns:
        Extracted text content from the Word document.
    """
    try:
        import docx2txt

        return docx2txt.process(file_path)
    except ImportError:
        logger.error("docx2txt is not installed. Install it with: pip install docx2txt")
        raise ImportError(
            "docx2txt is required for DOCX support. Run: pip install docx2txt"
        )


def load_markdown_file(file_path: str) -> str:
    """
    Load and return the content of a Markdown file.
    Treated as plain text since we care about the content, not rendering.

    Args:
        file_path: Path to the .md file.

    Returns:
        The text content of the Markdown file.
    """
    return load_text_file(file_path)


# File loader dispatch table
FILE_LOADERS = {
    ".txt": load_text_file,
    ".pdf": load_pdf_file,
    ".docx": load_docx_file,
    ".md": load_markdown_file,
}


# ============================================================================
# Document Processing
# ============================================================================

def load_uploaded_file(uploaded_file) -> Optional[Document]:
    """
    Process a Streamlit UploadedFile object and create a LangChain Document.

    This function saves the uploaded file to a temporary location, reads its
    content using the appropriate loader, cleans the text, and wraps it in
    a LangChain Document object with metadata.

    Args:
        uploaded_file: A Streamlit UploadedFile object.

    Returns:
        A LangChain Document with page_content and metadata, or None on failure.
    """
    file_name = uploaded_file.name
    file_extension = Path(file_name).suffix.lower()

    if file_extension not in FILE_LOADERS:
        logger.warning(f"Unsupported file type: {file_extension} for {file_name}")
        return None

    try:
        # Save uploaded file to temp directory for processing
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=file_extension
        ) as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_path = tmp_file.name

        # Load content using the appropriate loader
        loader_fn = FILE_LOADERS[file_extension]
        content = loader_fn(tmp_path)

        # Clean up temp file
        os.unlink(tmp_path)

        if not content or not content.strip():
            logger.warning(f"Empty content extracted from: {file_name}")
            return None

        # Clean the text content
        content = clean_text(content)

        # Create LangChain Document with metadata
        doc = Document(
            page_content=content,
            metadata={
                "source": file_name,
                "file_type": file_extension,
                "file_size": uploaded_file.size,
                "char_count": len(content),
                "word_count": len(content.split()),
            },
        )

        logger.info(
            f"Loaded document: {file_name} "
            f"({format_file_size(uploaded_file.size)}, "
            f"{len(content)} chars)"
        )
        return doc

    except Exception as e:
        logger.error(f"Error loading file {file_name}: {str(e)}")
        # Clean up temp file on error
        if "tmp_path" in locals():
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        return None


def load_multiple_files(uploaded_files: list) -> List[Document]:
    """
    Process multiple uploaded files and return a list of LangChain Documents.

    Args:
        uploaded_files: List of Streamlit UploadedFile objects.

    Returns:
        List of successfully loaded LangChain Document objects.
    """
    documents = []
    for uploaded_file in uploaded_files:
        doc = load_uploaded_file(uploaded_file)
        if doc is not None:
            documents.append(doc)

    logger.info(
        f"Successfully loaded {len(documents)}/{len(uploaded_files)} documents"
    )
    return documents


# ============================================================================
# Text Chunking
# ============================================================================

def chunk_documents(
    documents: List[Document],
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[Document]:
    """
    Split documents into smaller chunks for embedding generation.

    Uses LangChain's RecursiveCharacterTextSplitter which intelligently
    splits text at natural boundaries (paragraphs, sentences, words) while
    maintaining chunks within the specified size limit.

    Args:
        documents: List of LangChain Document objects to split.
        chunk_size: Maximum number of characters per chunk.
                    Defaults to CHUNKING_CONFIG['default_chunk_size'].
        chunk_overlap: Number of overlapping characters between chunks.
                       Defaults to CHUNKING_CONFIG['default_chunk_overlap'].

    Returns:
        List of Document chunks with preserved metadata plus chunk info.
    """
    if chunk_size is None:
        chunk_size = CHUNKING_CONFIG["default_chunk_size"]
    if chunk_overlap is None:
        chunk_overlap = CHUNKING_CONFIG["default_chunk_overlap"]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=CHUNKING_CONFIG["separators"],
        length_function=len,
        is_separator_regex=False,
    )

    all_chunks = []
    for doc in documents:
        chunks = text_splitter.split_documents([doc])

        # Add chunk-specific metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["total_chunks"] = len(chunks)
            chunk.metadata["chunk_size"] = len(chunk.page_content)

        all_chunks.extend(chunks)

    logger.info(
        f"Split {len(documents)} documents into {len(all_chunks)} chunks "
        f"(chunk_size={chunk_size}, overlap={chunk_overlap})"
    )
    return all_chunks


# ============================================================================
# Dataset Statistics
# ============================================================================

def compute_dataset_stats(documents: List[Document]) -> Dict[str, Any]:
    """
    Compute and return statistics about the loaded dataset.

    Args:
        documents: List of LangChain Document objects.

    Returns:
        Dictionary containing dataset statistics:
        - total_documents: Number of documents
        - total_characters: Total character count across all documents
        - total_words: Total word count
        - total_size_bytes: Total file size in bytes
        - avg_doc_length: Average document length in characters
        - file_types: Count of each file type
        - documents_info: List of per-document info dicts
    """
    if not documents:
        return {
            "total_documents": 0,
            "total_characters": 0,
            "total_words": 0,
            "total_size_bytes": 0,
            "avg_doc_length": 0,
            "file_types": {},
            "documents_info": [],
        }

    total_chars = sum(len(doc.page_content) for doc in documents)
    total_words = sum(doc.metadata.get("word_count", 0) for doc in documents)
    total_size = sum(doc.metadata.get("file_size", 0) for doc in documents)

    # Count file types
    file_types = {}
    for doc in documents:
        ft = doc.metadata.get("file_type", "unknown")
        file_types[ft] = file_types.get(ft, 0) + 1

    # Per-document info
    docs_info = []
    for doc in documents:
        docs_info.append({
            "name": doc.metadata.get("source", "Unknown"),
            "type": doc.metadata.get("file_type", "unknown"),
            "size": format_file_size(doc.metadata.get("file_size", 0)),
            "characters": doc.metadata.get("char_count", len(doc.page_content)),
            "words": doc.metadata.get("word_count", 0),
        })

    stats = {
        "total_documents": len(documents),
        "total_characters": total_chars,
        "total_words": total_words,
        "total_size_bytes": total_size,
        "total_size_formatted": format_file_size(total_size),
        "avg_doc_length": total_chars // len(documents) if documents else 0,
        "file_types": file_types,
        "documents_info": docs_info,
    }

    logger.info(
        f"Dataset stats: {stats['total_documents']} docs, "
        f"{stats['total_size_formatted']}, "
        f"{stats['total_words']} words"
    )
    return stats
