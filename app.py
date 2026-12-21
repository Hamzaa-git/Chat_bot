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
    page_title="DocuMind RAG | Hamza Khan",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #111936 0%, #090d16 55%, #070a12 100%);
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0d1322;
        border-right: 1px solid #1e293b;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(79,70,229,0.18), rgba(16,185,129,0.10));
        border: 1px solid rgba(99,102,241,0.35);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 18px;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
    }
    .hero-sub {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-top: 4px;
    }
    .pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        background: rgba(99,102,241,0.2);
        color: #a5b4fc;
        border: 1px solid rgba(99,102,241,0.35);
        margin-right: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def main():
    st.markdown(
        """
        <div class="hero-card">
            <span class="pill">FAISS Semantic Search</span>
            <span class="pill">all-MiniLM-L6-v2</span>
            <span class="pill">OCR Fallback</span>
            <span class="pill">Gemini RAG</span>
            <h1 class="hero-title">DocuMind — Multi-Format RAG Document Q&amp;A</h1>
            <p class="hero-sub">Upload PDFs, DOCX, Excel, TXT, or Images and ask grounded questions with inspectable source chunks.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "processed_files" not in st.session_state:
        st.session_state.processed_files = set()
    if "history" not in st.session_state:
        st.session_state.history = []

    with st.sidebar:
        st.header("Document Workspace")
        api_key_input = st.text_input(
            "Gemini API Key (optional)",
            type="password",
            help="Leave blank to use .env/secrets or Grounded Extractive fallback mode.",
        )

        uploaded_files = st.file_uploader(
            "Upload Documents",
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
                st.success(f"Indexed {new_files} new file(s) ({len(documents)} total chunks).")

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

        st.divider()
        st.caption(f"**Indexed Files ({len(st.session_state.processed_files)}) • Chunks ({len(documents)})**")
        for fname in sorted(st.session_state.processed_files):
            st.markdown(f"- `{fname}`")

    # Quick prompt chips
    c1, c2, c3 = st.columns(3)
    quick_prompt = None
    if c1.button("Summarize this document", use_container_width=True):
        quick_prompt = "Summarize the key points of this document."
    if c2.button("List key skills or metrics", use_container_width=True):
        quick_prompt = "What are the key skills, technologies, or metrics mentioned?"
    if c3.button("Extract action items", use_container_width=True):
        quick_prompt = "What are the main findings or action items?"

    # Render chat history
    for entry in st.session_state.history:
        if "user" in entry:
            with st.chat_message("user"):
                st.markdown(entry["user"])
        elif "bot" in entry:
            with st.chat_message("assistant"):
                st.markdown(entry["bot"])
                if entry.get("sources"):
                    with st.expander(f"View {len(entry['sources'])} Retrieved Context Chunks"):
                        for idx, src in enumerate(entry["sources"], 1):
                            st.caption(f"**Chunk {idx}**")
                            st.write(src)

    chat_input = st.chat_input("Ask anything about your uploaded documents...")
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
                api_key=api_key_input or None,
            )
            st.session_state.history.append({"bot": bot_response, "sources": retrieved_docs[:4]})
            st.rerun()


if __name__ == "__main__":
    os.makedirs("temp", exist_ok=True)
    main()
