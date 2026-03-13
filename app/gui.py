"""
==============================================================================
File: app/gui.py
Project: Semantic Search Module - AI Research Assistant
Course: CS-4015 Agentic AI | Homework 1, Phase 1
Author: Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
==============================================================================

Description:
    Streamlit GUI components and layout for the Semantic Search application.
    Implements the four main tabs of the application interface:

    Tab 1 - Data Selection:
        Upload documents, view dataset statistics, configure chunking.

    Tab 2 - Configuration:
        Select embedding model, choose vector database, generate embeddings
        and build the vector store index.

    Tab 3 - Semantic Search:
        Enter queries, set top-k, view ranked retrieval results with
        relevance scores and document previews.

    Tab 4 - Analysis:
        Run batch queries, evaluate retrieval quality, compare results
        across different configurations.

    Each tab is implemented as a separate function that renders its
    Streamlit components and handles user interactions.

Linked Files:
    - app/main.py               : Calls render_gui() as the main UI entry
    - app/config.py             : Uses all configuration constants
    - app/data_loader.py        : Called for document loading and chunking
    - app/embeddings_manager.py : Called for model initialization
    - app/vector_store_manager.py : Called for vector store creation
    - app/retrieval.py          : Called for semantic search execution
    - app/utils.py              : Uses session state helpers and formatters
==============================================================================
"""

import pandas as pd
import streamlit as st

from app.config import (
    APP_CONFIG,
    AUTHOR_INFO,
    CHUNKING_CONFIG,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_VECTOR_DB,
    EMBEDDING_MODELS,
    RETRIEVAL_CONFIG,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_FILE_TYPES,
    UI_CONFIG,
    VECTOR_DB_OPTIONS,
    ensure_directories,
    get_all_model_display_options,
)
from app.data_loader import (
    chunk_documents,
    compute_dataset_stats,
    load_multiple_files,
)
from app.embeddings_manager import EmbeddingsManager, get_available_models
from app.retrieval import SemanticSearchEngine
from app.utils import (
    Timer,
    format_duration,
    format_file_size,
    get_session_state,
    logger,
    reset_pipeline_state,
    truncate_text,
    update_session_state,
)
from app.vector_store_manager import VectorStoreManager


# ============================================================================
# Main GUI Renderer
# ============================================================================

def render_gui() -> None:
    """
    Render the complete Streamlit GUI with all four tabs.
    This is the main entry point called from app/main.py.
    """
    # Ensure storage directories exist
    ensure_directories()

    # Render sidebar
    render_sidebar()

    # Create the main tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📁 Data Selection",
        "⚙️ Configuration",
        "🔍 Semantic Search",
        "📊 Analysis",
    ])

    with tab1:
        render_data_selection_tab()

    with tab2:
        render_configuration_tab()

    with tab3:
        render_search_tab()

    with tab4:
        render_analysis_tab()


# ============================================================================
# Sidebar
# ============================================================================

def render_sidebar() -> None:
    """Render the sidebar with application info and pipeline status."""
    with st.sidebar:
        st.markdown("## 🔍 Semantic Search")
        st.markdown(f"**{APP_CONFIG['subtitle']}**")
        st.markdown("---")

        # Pipeline status
        st.markdown("### Pipeline Status")

        docs = get_session_state("documents", [])
        chunks = get_session_state("document_chunks", [])
        emb_ready = get_session_state("embeddings_generated", False)
        vs_ready = get_session_state("vector_store_ready", False)

        status_items = [
            ("Documents Loaded", len(docs) > 0, f"{len(docs)} files"),
            ("Documents Chunked", len(chunks) > 0, f"{len(chunks)} chunks"),
            ("Embeddings Generated", emb_ready, "Ready" if emb_ready else "Not ready"),
            ("Vector Store Built", vs_ready, "Ready" if vs_ready else "Not ready"),
        ]

        for label, is_done, detail in status_items:
            icon = "✅" if is_done else "⬜"
            st.markdown(f"{icon} **{label}**: {detail}")

        st.markdown("---")

        # Current configuration
        if emb_ready:
            st.markdown("### Current Config")
            model_id = get_session_state("embedding_model_id", "None")
            db_type = get_session_state("vector_db_type", "None")
            st.markdown(f"**Model**: {model_id.split('/')[-1] if model_id else 'None'}")
            st.markdown(f"**Vector DB**: {db_type}")

        st.markdown("---")

        # Author info
        st.markdown("### Author")
        st.markdown(f"**{AUTHOR_INFO['name']}**")
        st.markdown(f"Roll: {AUTHOR_INFO['roll_number']}")
        st.markdown(f"Section: {AUTHOR_INFO['section']}")
        st.markdown(f"{AUTHOR_INFO['course']}")


# ============================================================================
# Tab 1: Data Selection
# ============================================================================

def render_data_selection_tab() -> None:
    """
    Render the Data Selection tab.

    Allows users to:
    - Upload multiple documents (.txt, .pdf, .docx, .md)
    - View dataset statistics (count, size, word counts)
    - Configure text chunking parameters
    - Preview uploaded documents
    """
    st.header("📁 Data Selection")
    st.markdown(
        "Upload your academic documents to build the semantic search index. "
        "Supports **TXT**, **PDF**, **DOCX**, and **MD** files."
    )

    st.markdown("---")

    # --- File Upload Section ---
    st.subheader("Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose files to upload",
        type=SUPPORTED_EXTENSIONS,
        accept_multiple_files=True,
        help=f"Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}. "
             f"Upload at least 10-15 documents for best results.",
    )

    if uploaded_files:
        col1, col2 = st.columns([3, 1])
        with col1:
            st.info(f"📄 **{len(uploaded_files)}** file(s) selected for upload.")
        with col2:
            process_btn = st.button(
                "Process Files",
                type="primary",
                use_container_width=True,
            )

        if process_btn:
            with st.spinner("Loading and processing documents..."):
                # Load documents
                documents = load_multiple_files(uploaded_files)

                if documents:
                    update_session_state("documents", documents)

                    # Compute stats
                    stats = compute_dataset_stats(documents)
                    update_session_state("dataset_stats", stats)

                    # Reset downstream state since data changed
                    update_session_state("document_chunks", [])
                    update_session_state("embeddings_generated", False)
                    update_session_state("vector_store_ready", False)
                    update_session_state("vector_store", None)
                    update_session_state("search_results", [])

                    st.success(
                        f"✅ Successfully loaded **{len(documents)}** documents!"
                    )
                else:
                    st.error(
                        "❌ No documents could be loaded. "
                        "Please check your files and try again."
                    )

    # --- Dataset Statistics ---
    stats = get_session_state("dataset_stats")
    if stats and stats["total_documents"] > 0:
        st.markdown("---")
        st.subheader("Dataset Statistics")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Documents", stats["total_documents"])
        with col2:
            st.metric("Total Size", stats["total_size_formatted"])
        with col3:
            st.metric("Total Words", f"{stats['total_words']:,}")
        with col4:
            st.metric("Avg Doc Length", f"{stats['avg_doc_length']:,} chars")

        # File type distribution
        if stats["file_types"]:
            st.markdown("**File Type Distribution:**")
            type_cols = st.columns(len(stats["file_types"]))
            for i, (ftype, count) in enumerate(stats["file_types"].items()):
                with type_cols[i]:
                    st.metric(ftype.upper(), count)

        # Documents table
        st.markdown("**Document Details:**")
        docs_df = pd.DataFrame(stats["documents_info"])
        docs_df.columns = ["Name", "Type", "Size", "Characters", "Words"]
        st.dataframe(docs_df, use_container_width=True, hide_index=True)

        # --- Chunking Configuration ---
        st.markdown("---")
        st.subheader("Text Chunking Configuration")
        st.markdown(
            "Configure how documents are split into chunks for embedding. "
            "Smaller chunks give more precise results, larger chunks preserve more context."
        )

        col1, col2 = st.columns(2)
        with col1:
            chunk_size = st.slider(
                "Chunk Size (characters)",
                min_value=CHUNKING_CONFIG["min_chunk_size"],
                max_value=CHUNKING_CONFIG["max_chunk_size"],
                value=CHUNKING_CONFIG["default_chunk_size"],
                step=50,
                help="Maximum number of characters per chunk.",
            )
        with col2:
            chunk_overlap = st.slider(
                "Chunk Overlap (characters)",
                min_value=CHUNKING_CONFIG["min_chunk_overlap"],
                max_value=min(
                    CHUNKING_CONFIG["max_chunk_overlap"], chunk_size // 2
                ),
                value=min(
                    CHUNKING_CONFIG["default_chunk_overlap"], chunk_size // 2
                ),
                step=10,
                help="Number of characters overlapping between consecutive chunks.",
            )

        chunk_btn = st.button(
            "Split Documents into Chunks",
            type="primary",
            use_container_width=True,
        )

        if chunk_btn:
            documents = get_session_state("documents", [])
            if documents:
                with st.spinner("Splitting documents into chunks..."):
                    chunks = chunk_documents(
                        documents,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    update_session_state("document_chunks", chunks)

                    # Reset downstream state
                    update_session_state("embeddings_generated", False)
                    update_session_state("vector_store_ready", False)
                    update_session_state("vector_store", None)

                    st.success(
                        f"✅ Split **{len(documents)}** documents into "
                        f"**{len(chunks)}** chunks "
                        f"(size={chunk_size}, overlap={chunk_overlap})."
                    )
            else:
                st.warning("⚠️ Please upload documents first.")

        # Show chunk preview
        chunks = get_session_state("document_chunks", [])
        if chunks:
            st.markdown("---")
            st.subheader(f"Chunk Preview ({len(chunks)} total chunks)")

            preview_count = min(5, len(chunks))
            for i in range(preview_count):
                chunk = chunks[i]
                with st.expander(
                    f"Chunk {i + 1} | Source: {chunk.metadata.get('source', 'N/A')} "
                    f"| {len(chunk.page_content)} chars"
                ):
                    st.text(chunk.page_content[:500])
                    if len(chunk.page_content) > 500:
                        st.caption("... (truncated)")

            if len(chunks) > preview_count:
                st.caption(
                    f"Showing {preview_count} of {len(chunks)} chunks."
                )


# ============================================================================
# Tab 2: Configuration
# ============================================================================

def render_configuration_tab() -> None:
    """
    Render the Configuration tab.

    Allows users to:
    - Select a HuggingFace embedding model (preset or custom)
    - Choose a vector database (FAISS or Chroma)
    - Generate embeddings and build the vector store
    """
    st.header("⚙️ Embedding & Vector Store Configuration")
    st.markdown(
        "Select an embedding model and vector database, then generate "
        "embeddings for your uploaded documents."
    )

    chunks = get_session_state("document_chunks", [])
    if not chunks:
        st.warning(
            "⚠️ No document chunks available. "
            "Please go to **Data Selection** tab, upload documents, "
            "and split them into chunks first."
        )
        return

    st.info(f"📄 **{len(chunks)}** document chunks ready for embedding.")

    st.markdown("---")

    # --- Embedding Model Selection ---
    st.subheader("Embedding Model")

    model_options = get_all_model_display_options()
    model_display_names = list(model_options.keys())

    col1, col2 = st.columns([2, 1])

    with col1:
        use_custom = st.checkbox(
            "Use custom HuggingFace model",
            value=False,
            help="Enter a custom HuggingFace model name instead of using presets.",
        )

        if use_custom:
            custom_model = st.text_input(
                "Custom Model ID",
                placeholder="e.g., sentence-transformers/all-MiniLM-L12-v2",
                help="Enter the full HuggingFace model identifier.",
            )
            selected_model_id = custom_model if custom_model else None
        else:
            selected_display = st.selectbox(
                "Select Embedding Model",
                options=model_display_names,
                index=0,
                help="Choose from popular sentence-transformer models.",
            )
            selected_model_id = model_options[selected_display]

    with col2:
        if selected_model_id and selected_model_id in EMBEDDING_MODELS:
            info = EMBEDDING_MODELS[selected_model_id]
            st.markdown("**Model Details:**")
            st.markdown(f"- **Dimensions**: {info['dimensions']}")
            st.markdown(f"- **Speed**: {info['speed']}")
            st.markdown(f"- **Quality**: {info['quality']}")
            st.markdown(f"- **Max Seq Length**: {info['max_seq_length']}")
            st.caption(info["description"])

    st.markdown("---")

    # --- Vector Database Selection ---
    st.subheader("Vector Database")

    col1, col2 = st.columns(2)

    with col1:
        selected_db = st.radio(
            "Select Vector Database",
            options=list(VECTOR_DB_OPTIONS.keys()),
            index=0,
            help="Choose between FAISS and ChromaDB for vector storage.",
        )

    with col2:
        if selected_db:
            db_info = VECTOR_DB_OPTIONS[selected_db]
            st.markdown(f"**{db_info['full_name']}**")
            st.caption(db_info["description"])
            st.markdown("**Pros:**")
            for pro in db_info["pros"]:
                st.markdown(f"- ✅ {pro}")
            st.markdown("**Cons:**")
            for con in db_info["cons"]:
                st.markdown(f"- ⚠️ {con}")

    st.markdown("---")

    # --- Generate Embeddings Button ---
    st.subheader("Build Vector Store")

    if not selected_model_id:
        st.warning("⚠️ Please select or enter an embedding model.")
        return

    generate_btn = st.button(
        "🚀 Generate Embeddings & Build Vector Store",
        type="primary",
        use_container_width=True,
        help="This will download the model (if needed), generate embeddings "
             "for all chunks, and store them in the selected vector database.",
    )

    if generate_btn:
        progress_bar = st.progress(0, text="Starting...")

        try:
            # Step 1: Initialize embedding model
            progress_bar.progress(10, text="Loading embedding model...")
            st.info(f"🔄 Loading model: **{selected_model_id}**")

            emb_manager = EmbeddingsManager()
            emb_manager.initialize_model(selected_model_id)

            update_session_state("embedding_model_id", selected_model_id)
            progress_bar.progress(30, text="Model loaded. Generating embeddings...")

            # Step 2: Create vector store
            progress_bar.progress(40, text=f"Creating {selected_db} vector store...")
            st.info(
                f"🔄 Building **{selected_db}** index with "
                f"**{len(chunks)}** chunks..."
            )

            vs_manager = VectorStoreManager(db_type=selected_db)

            with Timer() as t:
                vs_manager.create_vector_store(
                    documents=chunks,
                    embeddings=emb_manager.get_embeddings(),
                )

            progress_bar.progress(80, text="Saving vector store...")

            # Step 3: Save vector store
            vs_manager.save_vector_store()

            progress_bar.progress(100, text="Complete!")

            # Update session state
            update_session_state("embeddings_generated", True)
            update_session_state("embedding_time", t.elapsed)
            update_session_state("vector_db_type", selected_db)
            update_session_state("vector_store", vs_manager)
            update_session_state("vector_store_ready", True)
            update_session_state("vector_store_doc_count", len(chunks))

            st.success(
                f"✅ Vector store built successfully!\n\n"
                f"- **Model**: {selected_model_id}\n"
                f"- **Database**: {selected_db}\n"
                f"- **Documents**: {len(chunks)} chunks\n"
                f"- **Time**: {format_duration(t.elapsed)}"
            )

            # Show model info
            model_info = emb_manager.get_model_info()
            store_info = vs_manager.get_store_info()

            with st.expander("📋 Configuration Details"):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Embedding Model:**")
                    for key, val in model_info.items():
                        st.markdown(f"- {key}: {val}")
                with col2:
                    st.markdown("**Vector Store:**")
                    for key, val in store_info.items():
                        if key != "metadata":
                            st.markdown(f"- {key}: {val}")

        except Exception as e:
            progress_bar.empty()
            st.error(f"❌ Error: {str(e)}")
            logger.error(f"Pipeline error: {str(e)}")


# ============================================================================
# Tab 3: Semantic Search
# ============================================================================

def render_search_tab() -> None:
    """
    Render the Semantic Search tab.

    Allows users to:
    - Enter natural language queries
    - Configure top-k results
    - View ranked results with relevance scores
    - Expand results to see full content and metadata
    """
    st.header("🔍 Semantic Search")
    st.markdown(
        "Search through your documents using natural language queries. "
        "The system retrieves the most semantically relevant document chunks."
    )

    vs_manager = get_session_state("vector_store")
    if not vs_manager or not get_session_state("vector_store_ready", False):
        st.warning(
            "⚠️ Vector store is not ready. "
            "Please go to **Configuration** tab to build the index first."
        )
        return

    st.markdown("---")

    # --- Query Input ---
    col1, col2 = st.columns([3, 1])

    with col1:
        query = st.text_input(
            "Enter your search query",
            placeholder="e.g., What is machine learning?",
            help="Type a natural language question or topic to search for.",
        )

    with col2:
        top_k = st.slider(
            "Top-K Results",
            min_value=RETRIEVAL_CONFIG["min_top_k"],
            max_value=RETRIEVAL_CONFIG["max_top_k"],
            value=RETRIEVAL_CONFIG["default_top_k"],
            help="Number of most relevant results to retrieve.",
        )

    search_btn = st.button(
        "🔍 Search",
        type="primary",
        use_container_width=True,
    )

    # --- Execute Search ---
    if search_btn and query:
        try:
            engine = SemanticSearchEngine(vs_manager)

            with st.spinner("Searching..."):
                search_output = engine.search(query=query, top_k=top_k)

            update_session_state("search_results", search_output)
            update_session_state("search_query", query)
            update_session_state("search_top_k", top_k)

        except Exception as e:
            st.error(f"❌ Search failed: {str(e)}")

    elif search_btn and not query:
        st.warning("⚠️ Please enter a search query.")

    # --- Display Results ---
    search_output = get_session_state("search_results")
    if search_output and isinstance(search_output, dict) and search_output.get("results"):
        st.markdown("---")
        st.subheader(f"Search Results")

        # Result summary
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Query", truncate_text(search_output["query"], 40))
        with col2:
            st.metric("Results Found", search_output["total_results"])
        with col3:
            st.metric("Search Time", search_output["search_time"])

        st.markdown("---")

        # Individual results
        for result in search_output["results"]:
            relevance_color = (
                "🟢" if result["relevance"] > 60
                else "🟡" if result["relevance"] > 40
                else "🔴"
            )

            with st.expander(
                f"#{result['rank']} {relevance_color} "
                f"**{result['source']}** | "
                f"Relevance: {result['relevance']}% | "
                f"Score: {result['score']}"
            ):
                st.markdown(f"**Source**: {result['source']}")
                st.markdown(
                    f"**Chunk**: {result['chunk_index']}/{result['total_chunks']} | "
                    f"**Length**: {result['content_length']} chars"
                )
                st.markdown("---")
                st.markdown("**Content:**")
                st.text(result["content"])

    elif search_output and isinstance(search_output, dict):
        st.info("No results found for the query. Try a different search term.")


# ============================================================================
# Tab 4: Analysis
# ============================================================================

def render_analysis_tab() -> None:
    """
    Render the Analysis tab.

    Allows users to:
    - Run multiple test queries for evaluation
    - View retrieval results in a tabular format
    - Analyze retrieval quality across queries
    """
    st.header("📊 Retrieval Evaluation & Analysis")
    st.markdown(
        "Evaluate the quality of semantic retrieval by running multiple "
        "test queries and analyzing the results."
    )

    vs_manager = get_session_state("vector_store")
    if not vs_manager or not get_session_state("vector_store_ready", False):
        st.warning(
            "⚠️ Vector store is not ready. "
            "Please build the index in the **Configuration** tab first."
        )
        return

    st.markdown("---")

    # --- Test Queries Input ---
    st.subheader("Test Queries")
    st.markdown(
        "Enter multiple test queries (one per line) to evaluate "
        "retrieval quality across different questions."
    )

    default_queries = (
        "What is machine learning?\n"
        "Explain neural networks\n"
        "How does deep learning work?\n"
        "What are the applications of AI?"
    )

    queries_text = st.text_area(
        "Test Queries (one per line)",
        value=default_queries,
        height=150,
        help="Enter one query per line. These will all be searched.",
    )

    col1, col2 = st.columns(2)
    with col1:
        analysis_top_k = st.slider(
            "Top-K for Analysis",
            min_value=1,
            max_value=10,
            value=3,
            key="analysis_top_k",
            help="Number of results per query for analysis.",
        )
    with col2:
        run_analysis_btn = st.button(
            "🔬 Run Analysis",
            type="primary",
            use_container_width=True,
        )

    # --- Run Analysis ---
    if run_analysis_btn:
        queries = [q.strip() for q in queries_text.strip().split("\n") if q.strip()]

        if not queries:
            st.warning("⚠️ Please enter at least one query.")
            return

        engine = SemanticSearchEngine(vs_manager)

        with st.spinner(f"Running analysis on {len(queries)} queries..."):
            with Timer() as t:
                batch_results = engine.batch_search(
                    queries=queries, top_k=analysis_top_k
                )

        update_session_state("analysis_results", batch_results)
        update_session_state("analysis_queries", queries)

        st.success(
            f"✅ Analysis complete! Processed **{len(queries)}** queries "
            f"in **{format_duration(t.elapsed)}**."
        )

    # --- Display Analysis Results ---
    batch_results = get_session_state("analysis_results", [])
    if batch_results:
        st.markdown("---")
        st.subheader("Analysis Results")

        # Summary metrics
        total_queries = len(batch_results)
        total_results = sum(r.get("total_results", 0) for r in batch_results)
        avg_results = total_results / total_queries if total_queries > 0 else 0

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Queries", total_queries)
        with col2:
            st.metric("Total Results", total_results)
        with col3:
            st.metric("Avg Results/Query", f"{avg_results:.1f}")

        st.markdown("---")

        # Per-query results
        for i, result in enumerate(batch_results):
            query = result.get("query", f"Query {i + 1}")
            num_results = result.get("total_results", 0)
            search_time = result.get("search_time", "N/A")

            with st.expander(
                f"Query {i + 1}: \"{truncate_text(query, 60)}\" | "
                f"{num_results} results | {search_time}"
            ):
                if result.get("error"):
                    st.error(f"Error: {result['error']}")
                    continue

                if result.get("results"):
                    # Create a summary table
                    table_data = []
                    for r in result["results"]:
                        table_data.append({
                            "Rank": r["rank"],
                            "Source": r["source"],
                            "Relevance (%)": r["relevance"],
                            "Score": r["score"],
                            "Content Preview": truncate_text(
                                r["content"], 100
                            ),
                        })

                    df = pd.DataFrame(table_data)
                    st.dataframe(df, use_container_width=True, hide_index=True)
                else:
                    st.info("No results found for this query.")

        # --- Aggregate Analysis ---
        st.markdown("---")
        st.subheader("Aggregate Analysis")

        # Compute aggregate statistics
        all_relevance_scores = []
        source_frequency = {}
        for result in batch_results:
            for r in result.get("results", []):
                all_relevance_scores.append(r["relevance"])
                source = r["source"]
                source_frequency[source] = source_frequency.get(source, 0) + 1

        if all_relevance_scores:
            col1, col2, col3 = st.columns(3)
            with col1:
                avg_relevance = sum(all_relevance_scores) / len(
                    all_relevance_scores
                )
                st.metric(
                    "Avg Relevance Score",
                    f"{avg_relevance:.1f}%",
                )
            with col2:
                max_relevance = max(all_relevance_scores)
                st.metric("Max Relevance", f"{max_relevance:.1f}%")
            with col3:
                min_relevance = min(all_relevance_scores)
                st.metric("Min Relevance", f"{min_relevance:.1f}%")

            # Source frequency chart
            if source_frequency:
                st.markdown("**Most Frequently Retrieved Documents:**")
                freq_df = pd.DataFrame(
                    list(source_frequency.items()),
                    columns=["Document", "Retrieval Count"],
                ).sort_values("Retrieval Count", ascending=False)
                st.dataframe(freq_df, use_container_width=True, hide_index=True)

        # Configuration summary
        with st.expander("📋 Configuration Used for Analysis"):
            model_id = get_session_state("embedding_model_id", "Unknown")
            db_type = get_session_state("vector_db_type", "Unknown")
            doc_count = get_session_state("vector_store_doc_count", 0)

            st.markdown(f"- **Embedding Model**: {model_id}")
            st.markdown(f"- **Vector Database**: {db_type}")
            st.markdown(f"- **Total Chunks in Index**: {doc_count}")
            st.markdown(f"- **Queries Tested**: {len(batch_results)}")
            st.markdown(f"- **Top-K per Query**: {get_session_state('analysis_top_k', 3)}")
