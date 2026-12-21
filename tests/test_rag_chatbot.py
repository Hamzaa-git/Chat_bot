from __future__ import annotations

import os
from pathlib import Path

from load_documents import (
    _chunk_text,
    _is_broad_query,
    add_documents_to_index,
    documents,
    index,
    load_documents,
    load_sample_enterprise_pack,
    reset_documents_index,
    retrieve_relevant_documents,
    retrieve_relevant_documents_with_sources,
)


def test_chunk_text_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(650))
    chunks = _chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) == 3
    assert chunks[0].split()[-50:] == chunks[1].split()[:50]


def test_broad_query_detection() -> None:
    assert _is_broad_query("Summarize this document") is True
    assert _is_broad_query("What is the invoice total?") is False


def test_incremental_faiss_indexing_and_retrieval(tmp_path: Path) -> None:
    reset_documents_index()
    f1 = tmp_path / "doc1.txt"
    f1.write_text("FastAPI powers the backend REST APIs and Pydantic validates requests.", encoding="utf-8")
    load_documents(str(f1))
    add_documents_to_index()
    first_count = index.ntotal
    assert first_count == 1

    f2 = tmp_path / "doc2.txt"
    f2.write_text("PostgreSQL stores relational customer records and Redis handles caching.", encoding="utf-8")
    load_documents(str(f2))
    add_documents_to_index()
    assert index.ntotal == 2
    assert len(documents) == 2

    results = retrieve_relevant_documents("Which database handles caching?")
    assert len(results) >= 1
    assert "Redis" in results[0]


def test_real_pdf_loading() -> None:
    pdf_path = Path(__file__).resolve().parent.parent.parent / "Hamza_GenAI_Agentic_AI_Developer.pdf"
    if not pdf_path.exists():
        return
    reset_documents_index()
    load_documents(str(pdf_path))
    add_documents_to_index()
    assert index.ntotal >= 1
    hits = retrieve_relevant_documents("What are Hamza's GenAI projects?")
    assert len(hits) >= 1


def test_sample_enterprise_pack_and_source_citations() -> None:
    reset_documents_index()
    loaded = load_sample_enterprise_pack()
    assert len(loaded) == 2
    results = retrieve_relevant_documents_with_sources("What is the uptime SLA and critical response time?")
    assert len(results) >= 1
    assert results[0]["source"] == "Enterprise_SaaS_MSA_and_SLA.txt"
    assert 0.0 < float(results[0]["score"]) <= 1.0

