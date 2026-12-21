from __future__ import annotations

import os
import streamlit as st
from google import genai
from google.genai import errors, types

from utils import load_env

generation_config = types.GenerateContentConfig(
    temperature=0.3,
    top_p=0.95,
    top_k=40,
    max_output_tokens=8192,
    system_instruction=(
        "You are a precise document Q&A assistant. Answer questions strictly based on the "
        "provided context. If the context does not contain enough information to fully answer "
        "the query, clearly state what is and isn't covered — do not infer, speculate, or "
        "add information beyond what is explicitly present in the context."
    ),
)


def _get_client(api_key: str) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            api_version="v1alpha",
            retry_options=types.HttpRetryOptions(
                attempts=4,
                initial_delay=5000,
                max_delay=30000,
                exp_base=2.0,
                jitter=True,
                http_status_codes=[429, 500, 502, 503],
            ),
        ),
    )


def generate_response(
    query,
    retrieved_docs,
    chat_history,
    api_key: str | None = None,
    mode: str = "General Q&A",
) -> str:
    if not retrieved_docs:
        return "No relevant context was found in the indexed documents for that query."

    resolved_key = (api_key or load_env(required=False) or "").strip()
    if not resolved_key:
        top_passages = "\n\n".join(f"> {doc[:500]}" for doc in retrieved_docs[:2])
        return f"**Grounded Answer (from indexed sources):**\n\n{top_passages}"

    mode_instructions = {
        "Executive Brief": "Format the answer as concise executive bullet points highlighting key metrics, outcomes, and decisions.",
        "Contract & Risk Audit": "Focus on SLAs, obligations, compliance terms, financial clauses, and operational risks.",
        "General Q&A": "Provide a clear, direct, and well-structured answer.",
    }
    style_hint = mode_instructions.get(mode, mode_instructions["General Q&A"])

    context = "\n\n".join(retrieved_docs)
    prompt = f"Style: {style_hint}\n\nContext:\n{context}\n\nRecent History:\n{chat_history[-6:]}\n\nQuery:\n{query}"

    try:
        client = _get_client(resolved_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=generation_config,
        )
        return (response.text or "").strip() or "No response generated."
    except errors.APIError as e:
        if e.code == 429:
            st.warning("Rate limit reached. Falling back to retrieved context.")
        else:
            st.error(f"Gemini API error ({e.code}): {e.message}")
        return f"**Retrieved Context Fallback:**\n\n{retrieved_docs[0][:600]}"
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return f"**Retrieved Context Fallback:**\n\n{retrieved_docs[0][:600]}"
