import os
from pathlib import Path
from dotenv import load_dotenv

# ==========================================================
# Paths & Environment Setup
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

REPORTS_DIR = BASE_DIR / "reports"
CHARTS_DIR = BASE_DIR / "charts"

REPORTS_DIR.mkdir(exist_ok=True)
CHARTS_DIR.mkdir(exist_ok=True)

# ==========================================================
# Gemini Model Configuration
# ==========================================================

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = [
    m for m in dict.fromkeys([MODEL_NAME, "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-flash-latest"]) if m
]
TEMPERATURE = 0.2

# ==========================================================
# Chart & Market Data Defaults
# ==========================================================

DEFAULT_HISTORY_PERIOD = "6mo"
ALLOWED_PERIODS = {"1mo", "3mo", "6mo", "1y", "2y", "5y", "ytd"}
SHORT_MA = 50


def get_google_api_key() -> str:
    """Read GOOGLE_API_KEY from environment variables or Streamlit secrets."""
    env_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        import streamlit as st

        secret_key = st.secrets.get("GOOGLE_API_KEY", "")
        if isinstance(secret_key, str):
            return secret_key.strip()
    except Exception:
        pass

    return ""
