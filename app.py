import os
import streamlit as st
from load_documents import (
    add_documents_to_index,
    documents,
    load_documents,
    reset_documents_index,
    retrieve_relevant_documents,
)
from gemini import generate_response
from utils import load_env

load_env(required=False)

st.set_page_config(
    page_title="DocuMind RAG | Document Q&A",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# StitchMCP DocuMind RAG Design System (#070B14 / #0F1624 / #6366F1 / #10B981)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background-color: #070B14;
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F1624;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    .glass-header {
        background: rgba(15, 22, 36, 0.75);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 18px 24px;
        margin-bottom: 18px;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
    }
    .brand-title {
        font-size: 1.5rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
    }
    .brand-sub {
        font-size: 0.875rem;
        color: #94A3B8;
        margin-top: 2px;
    }
    .status-row {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
    }
    .pill-emerald {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        font-weight: 500;
        padding: 4px 11px;
        border-radius: 9999px;
        background: rgba(16, 185, 129, 0.12);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.25);
    }
    .pill-indigo {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        font-weight: 500;
        padding: 4px 11px;
        border-radius: 9999px;
        background: rgba(99, 102, 241, 0.14);
        color: #A5B4FC;
        border: 1px solid rgba(99, 102, 241, 0.28);
    }
    .doc-item {
        background: #161F33;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-left: 2px solid #6366F1;
        border-radius: 8px;
        padding: 8px 10px;
        margin-bottom: 6px;
        font-size: 13px;
        color: #DFE2F0;
    }
    .stButton > button {
        background-color: #161F33;
        color: #F8FAFC;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.15s ease;
    }
    .stButton > button:hover {
        background-color: #1E293B;
        border-color: #6366F1;
        color: #FFFFFF;
    }
    div[data-testid="stChatMessage"] {
        background-color: #0F1624;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def main():
    st.markdown(
        """
        <div class="glass-header">
            <div>
                <h1 class="brand-title">DocuMind RAG</h1>
                <div class="brand-sub">Multi-format document intelligence &amp; grounded Q&amp;A workspace</div>
            </div>
            <div class="status-row">
                <span class="pill-emerald">&#9679; FAISS Semantic Search</span>
                <span class="pill-indigo">OCR Fallback Ready</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "processed_files" not in st.session_state:
        st.session_state.processed_files = set()
    if "history" not in st.session_state:
        st.session_state.history = []

    with st.sidebar:
        st.markdown("### Document Workspace")
        uploaded_files = st.file_uploader(
            "Drop files or browse",
            type=["txt", "pdf", "docx", "xlsx", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            os.makedirs("temp", exist_ok=True)
            new_files = 0
            for uploaded_file in uploaded_files:
                if uploaded_file.name in st.session_state.processed_files:
                    continue
                file_path = f"temp/{uploaded_file.name}"
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.read())
                load_documents(file_path)
                st.session_state.processed_files.add(uploaded_file.name)
                new_files += 1
            if new_files > 0:
                add_documents_to_index()
                st.success(f"Indexed {new_files} new file(s) ({len(documents)} chunks).")

        st.markdown(
            f"<div style='font-family:JetBrains Mono,monospace;font-size:11px;color:#94A3B8;margin:10px 0 6px;'>INDEXED DOCUMENTS ({len(st.session_state.processed_files)}) &bull; {len(documents)} CHUNKS</div>",
            unsafe_allow_html=True,
        )
        for fname in sorted(st.session_state.processed_files):
            st.markdown(f'<div class="doc-item">{fname}</div>', unsafe_allow_html=True)

        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Reset Index", use_container_width=True):
                reset_documents_index()
                st.session_state.processed_files = set()
                st.rerun()
        with col_b:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.history = []
                st.rerun()

    # Quick-action prompt chips
    c1, c2, c3 = st.columns(3)
    quick_prompt = None
    if c1.button("Summarize document", use_container_width=True):
        quick_prompt = "Summarize the key points of this document."
    if c2.button("Key metrics & skills", use_container_width=True):
        quick_prompt = "What are the key skills, technologies, or metrics mentioned?"
    if c3.button("Action items", use_container_width=True):
        quick_prompt = "What are the main findings or action items?"

    # Empty state when no files uploaded yet
    if not st.session_state.processed_files and not st.session_state.history:
        st.info("Upload a PDF, DOCX, Excel, TXT, or Image in the left sidebar to begin asking grounded questions.")

    # Conversation thread
    for entry in st.session_state.history:
        if "user" in entry:
            with st.chat_message("user"):
                st.markdown(entry["user"])
        elif "bot" in entry:
            with st.chat_message("assistant"):
                st.markdown(entry["bot"])
                if entry.get("sources"):
                    with st.expander(f"Retrieved Context Sources ({len(entry['sources'])} chunks)"):
                        for idx, src in enumerate(entry["sources"], 1):
                            st.caption(f"Chunk {idx}")
                            st.write(src)

    chat_input = st.chat_input("Ask a question about your indexed documents...")
    user_query = quick_prompt or chat_input

    if user_query:
        if not st.session_state.processed_files:
            st.warning("Please upload at least one document in the sidebar first.")
        else:
            retrieved_docs = retrieve_relevant_documents(user_query)
            st.session_state.history.append({"user": user_query})
            bot_response = generate_response(
                user_query,
                retrieved_docs,
                st.session_state.history,
            )
            st.session_state.history.append({"bot": bot_response, "sources": retrieved_docs[:4]})
            st.rerun()


if __name__ == "__main__":
    os.makedirs("temp", exist_ok=True)
    main()
