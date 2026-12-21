import os
import streamlit as st

st.set_page_config(
    page_title="DocuMind AI | Enterprise Document Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

from load_documents import (
    add_documents_to_index,
    documents,
    load_documents,
    load_sample_enterprise_pack,
    reset_documents_index,
    retrieve_relevant_documents_with_sources,
)
from gemini import generate_response
from utils import load_env

load_env(required=False)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
        visibility: hidden !important;
        display: none !important;
    }
    [data-testid="stHeader"] { background: transparent !important; }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background: radial-gradient(ellipse 80% 50% at 50% -10%, rgba(99, 102, 241, 0.16), transparent),
                    #070B14;
        color: #F8FAFC;
    }
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 5rem !important;
        max-width: 980px !important;
    }

    section[data-testid="stSidebar"] {
        background-color: #0B1120 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.07);
    }

    [data-testid="stFileUploaderDropzone"] {
        background-color: #0F172A !important;
        border: 1.5px dashed rgba(99, 102, 241, 0.45) !important;
        border-radius: 12px !important;
        padding: 14px !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #818CF8 !important;
        background-color: #131D35 !important;
    }

    .dm-header {
        background: rgba(15, 22, 36, 0.78);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 18px 22px;
        margin-bottom: 18px;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
    }
    .dm-brand { display: flex; align-items: center; gap: 12px; }
    .dm-logo {
        width: 40px; height: 40px; border-radius: 10px;
        background: linear-gradient(135deg, #6366F1, #10B981);
        display: flex; align-items: center; justify-content: center;
        font-weight: 700; font-size: 18px; color: #FFFFFF;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35);
    }
    .dm-title { font-size: 1.3rem; font-weight: 600; letter-spacing: -0.02em; color: #F8FAFC; margin: 0; }
    .dm-sub { font-size: 0.82rem; color: #94A3B8; margin-top: 2px; }
    .dm-pills { display: flex; gap: 8px; flex-wrap: wrap; }
    .pill-green {
        font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 4px 10px;
        border-radius: 9999px; background: rgba(16, 185, 129, 0.12);
        color: #34D399; border: 1px solid rgba(16, 185, 129, 0.28);
    }
    .pill-indigo {
        font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 4px 10px;
        border-radius: 9999px; background: rgba(99, 102, 241, 0.14);
        color: #A5B4FC; border: 1px solid rgba(99, 102, 241, 0.28);
    }

    .welcome-grid {
        display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px; margin: 14px 0 18px 0;
    }
    @media (max-width: 768px) { .welcome-grid { grid-template-columns: 1fr; } }
    .cap-card {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px; padding: 16px;
    }
    .cap-title { font-size: 0.9rem; font-weight: 600; color: #F1F5F9; margin-bottom: 4px; }
    .cap-desc { font-size: 0.78rem; color: #94A3B8; line-height: 1.45; }

    .doc-badge {
        display: flex; align-items: center; gap: 8px;
        background: #131C31; border: 1px solid rgba(255, 255, 255, 0.07);
        border-left: 3px solid #6366F1; border-radius: 8px;
        padding: 8px 10px; margin-bottom: 6px; font-size: 12.5px; color: #E2E8F0;
        word-break: break-word;
    }
    .doc-dot { width: 7px; height: 7px; border-radius: 9999px; background: #10B981; flex-shrink: 0; }

    .src-meta {
        font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #34D399;
        margin-bottom: 4px;
    }

    .stButton > button, .stDownloadButton > button {
        background: rgba(22, 31, 51, 0.92) !important;
        color: #E2E8F0 !important;
        border: 1px solid rgba(255, 255, 255, 0.09) !important;
        border-radius: 9999px !important;
        font-size: 0.8rem !important; font-weight: 500 !important;
        padding: 0.42rem 0.9rem !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: rgba(99, 102, 241, 0.22) !important;
        border-color: #6366F1 !important; color: #FFFFFF !important;
    }

    div[data-testid="stChatMessage"] {
        background: #0F1624 !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 14px !important;
        padding: 14px 18px !important;
        margin-bottom: 12px !important;
    }

    [data-testid="stChatInput"] {
        background-color: #0F1624 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 14px !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: #6366F1 !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.2) !important;
    }
    [data-testid="stChatInput"] textarea { color: #F8FAFC !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _export_markdown(history: list[dict]) -> str:
    lines = ["# DocuMind AI — Document Intelligence Report\n"]
    for item in history:
        if "user" in item:
            lines.append(f"### Question\n{item['user']}\n")
        elif "bot" in item:
            lines.append(f"### Answer\n{item['bot']}\n")
            if item.get("sources"):
                lines.append("**Verified Sources:**")
                for s in item["sources"]:
                    pct = int(round(float(s["score"]) * 100))
                    lines.append(f"- `{s['source']}` ({pct}% match): {s['text'][:200]}...")
                lines.append("")
    return "\n".join(lines)


def main():
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = set()
    if "history" not in st.session_state:
        st.session_state.history = []

    st.markdown(
        """
        <div class="dm-header">
            <div class="dm-brand">
                <div class="dm-logo">D</div>
                <div>
                    <h1 class="dm-title">DocuMind AI</h1>
                    <div class="dm-sub">Enterprise Document Intelligence &amp; Grounded Q&amp;A</div>
                </div>
            </div>
            <div class="dm-pills">
                <span class="pill-green">&#9679; Source-Verified Answers</span>
                <span class="pill-indigo">Multi-Format + OCR</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown(
            "<div style='font-size:0.95rem;font-weight:600;color:#F8FAFC;margin-bottom:8px;'>Knowledge Workspace</div>",
            unsafe_allow_html=True,
        )

        analysis_mode = st.selectbox(
            "Analysis Mode",
            ["General Q&A", "Executive Brief", "Contract & Risk Audit"],
            help="Tailors how DocuMind structures answers from your documents.",
        )

        uploaded_files = st.file_uploader(
            "Upload Contracts, Reports, Sheets, or Scans",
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
                st.success(f"Indexed {new_files} file(s) ({len(documents)} chunks).")

        if st.button("Load Sample Enterprise Docs", use_container_width=True):
            loaded = load_sample_enterprise_pack()
            st.session_state.processed_files.update(loaded)
            st.rerun()

        st.markdown(
            f"<div style='font-family:JetBrains Mono,monospace;font-size:11px;color:#94A3B8;margin:14px 0 8px;'>ACTIVE DOCUMENTS ({len(st.session_state.processed_files)}) &bull; {len(documents)} SECTIONS</div>",
            unsafe_allow_html=True,
        )
        if st.session_state.processed_files:
            for fname in sorted(st.session_state.processed_files):
                st.markdown(
                    f'<div class="doc-badge"><span class="doc-dot"></span><span>{fname}</span></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                "<div style='font-size:12px;color:#64748B;padding:4px 0;'>Upload files or load the sample pack above.</div>",
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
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

        if st.session_state.history:
            st.download_button(
                "Export Q&A Report (.md)",
                data=_export_markdown(st.session_state.history),
                file_name="documind_report.md",
                mime="text/markdown",
                use_container_width=True,
            )

    # Empty state with 1-click sample loader
    if not st.session_state.processed_files and not st.session_state.history:
        st.markdown(
            """
            <div class="welcome-grid">
                <div class="cap-card">
                    <div class="cap-title">Instant Contract &amp; Report Q&amp;A</div>
                    <div class="cap-desc">Extract SLAs, revenue metrics, and compliance terms from PDFs, Word, and Excel in seconds.</div>
                </div>
                <div class="cap-card">
                    <div class="cap-title">Verified Source Citations</div>
                    <div class="cap-desc">Every answer cites the exact source document and similarity match score to eliminate guesswork.</div>
                </div>
                <div class="cap-card">
                    <div class="cap-title">Scanned PDF &amp; Image OCR</div>
                    <div class="cap-desc">Automatic OCR fallback reads scanned contracts, invoices, and screenshots seamlessly.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("⚡ Try Instant Demo (Load Sample SaaS Contract & Q4 Revenue Brief)"):
            loaded = load_sample_enterprise_pack()
            st.session_state.processed_files.update(loaded)
            st.rerun()

    # Quick-action prompt chips
    c1, c2, c3 = st.columns(3)
    quick_prompt = None
    if c1.button("✦ Executive Summary", use_container_width=True):
        quick_prompt = "Summarize the key metrics, SLAs, and highlights across these documents."
    if c2.button("✦ SLAs & Refund Policy", use_container_width=True):
        quick_prompt = "What are the uptime SLA, critical response time, and refund terms?"
    if c3.button("✦ Risks & Action Items", use_container_width=True):
        quick_prompt = "What operational risks and next-quarter action items are identified?"

    # Conversation thread
    for entry in st.session_state.history:
        if "user" in entry:
            with st.chat_message("user"):
                st.markdown(entry["user"])
        elif "bot" in entry:
            with st.chat_message("assistant"):
                st.markdown(entry["bot"].replace("$", "\\$"))
                if entry.get("sources"):
                    with st.expander(f"Verified Sources ({len(entry['sources'])} matched passages)"):
                        for s in entry["sources"]:
                            pct = int(round(float(s["score"]) * 100))
                            st.markdown(
                                f'<div class="src-meta">{s["source"]} &bull; {pct}% relevance</div>',
                                unsafe_allow_html=True,
                            )
                            st.text(s["text"])

    chat_input = st.chat_input("Ask a question about your contracts, reports, or policies...")
    user_query = quick_prompt or chat_input

    if user_query:
        if not st.session_state.processed_files:
            # Auto-load sample pack if user clicks a quick prompt immediately, so demo never dead-ends!
            loaded = load_sample_enterprise_pack()
            st.session_state.processed_files.update(loaded)

        retrieved_items = retrieve_relevant_documents_with_sources(user_query)
        retrieved_texts = [item["text"] for item in retrieved_items]
        st.session_state.history.append({"user": user_query})
        bot_response = generate_response(
            user_query,
            retrieved_texts,
            st.session_state.history,
            mode=analysis_mode,
        )
        st.session_state.history.append({"bot": bot_response, "sources": retrieved_items[:4]})
        st.rerun()


if __name__ == "__main__":
    os.makedirs("temp", exist_ok=True)
    main()
