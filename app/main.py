"""
==============================================================================
File: app/main.py
Project: Semantic Search Module - AI Research Assistant
Course: CS-4015 Agentic AI | Homework 1, Phase 1
Author: Umer Farooq (22I-0891) | Section: CS-9C | i220891@nu.edu.pk
==============================================================================

Description:
    Main entry point for the Semantic Search Streamlit application.
    This file configures the Streamlit page settings, initializes the
    application session state, and renders the GUI.

    To run the application (from project root):
        streamlit run app/main.py

    This module handles:
    - Streamlit page configuration (title, icon, layout)
    - Session state initialization for all pipeline variables
    - Calling the main GUI renderer from gui.py
    - Application-level error handling

Linked Files:
    - app/gui.py    : Contains all GUI components rendered by this entry point
    - app/config.py : Provides APP_CONFIG for page configuration
    - app/utils.py  : Provides init_session_state() and logging setup
==============================================================================
"""

from pathlib import Path
import sys

import streamlit as st

# Ensure project root is on sys.path so that `import app.*` works when
# Streamlit executes this file with the working directory set to `app/`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import APP_CONFIG, AUTHOR_INFO  # type: ignore  # noqa: E402
from app.utils import init_session_state, logger  # type: ignore  # noqa: E402


def main() -> None:
    """
    Main function that sets up and runs the Streamlit application.

    Configures the page, initializes session state, and renders
    the complete GUI with all four functional tabs.
    """
    # --- Page Configuration ---
    st.set_page_config(
        page_title=APP_CONFIG["title"],
        page_icon=APP_CONFIG["page_icon"],
        layout=APP_CONFIG["layout"],
        initial_sidebar_state="expanded",
    )

    # --- Initialize Session State ---
    init_session_state()

    # --- Application Header ---
    st.title(f"{APP_CONFIG['page_icon']} {APP_CONFIG['title']}")
    st.caption(
        f"{APP_CONFIG['subtitle']} | "
        f"{AUTHOR_INFO['name']} ({AUTHOR_INFO['roll_number']}) | "
        f"{AUTHOR_INFO['course']}"
    )

    # --- Render GUI ---
    try:
        from app.gui import render_gui
        render_gui()
    except Exception as e:
        logger.error(f"Application error: {str(e)}")
        st.error(
            f"An unexpected error occurred: {str(e)}\n\n"
            f"Please check the logs for details and try refreshing the page."
        )


# ============================================================================
# Application Entry Point
# ============================================================================

if __name__ == "__main__":
    main()
