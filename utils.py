import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv


def load_env(required: bool = False) -> str | None:
    """Load GEMINI_API_KEY from .env, environment, or Streamlit secrets."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key or api_key == "Your-gemini-api-key":
        api_key = None
        has_local_secrets = (
            (Path.home() / ".streamlit" / "secrets.toml").exists()
            or (Path.cwd() / ".streamlit" / "secrets.toml").exists()
            or bool(os.getenv("STREAMLIT_SHARING_MODE"))
        )
        if has_local_secrets:
            try:
                secret_val = st.secrets.get("GEMINI_API_KEY")
                if secret_val and secret_val != "Your-gemini-api-key":
                    api_key = secret_val
                    os.environ["GEMINI_API_KEY"] = api_key
            except Exception:
                pass

    if required and not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. Set it in .env, Streamlit secrets, or environment."
        )
    return api_key
