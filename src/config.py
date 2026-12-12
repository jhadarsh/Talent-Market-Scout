"""Configuration: environment, model factory and every tunable threshold."""
from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()


def _get_secret(name: str) -> str:
    """Fallback to Streamlit Cloud secrets when running deployed."""
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return ""


def env(name: str, default: str = "") -> str:
    """Read an env var (or Streamlit secret), ignoring inline comments and unfilled template values."""
    raw = os.getenv(name) or _get_secret(name)
    value = raw.split(" #")[0].strip()
    return default if not value or value.startswith("your_") else value

# Confidence tags: based on how many postings support a finding.
HIGH_CONFIDENCE_MIN = 25
MEDIUM_CONFIDENCE_MIN = 8
LOW_SHARE_DOWNGRADE = 0.20       # finding seen in <20% of its base drops one level
LOW_DISCLOSURE_DOWNGRADE = 30.0  # salary findings drop one level below this % disclosed

# Search behaviour
MIN_RELEVANT_POSTINGS = 5
MAX_RETRIES = 2
BATCH_SIZE = 50
DEFAULT_MAX_DAYS_OLD = 30
TARGET_POSTINGS = int(env("TARGET_POSTINGS", "250"))
MAX_API_CALLS_PER_RUN = int(env("MAX_API_CALLS_PER_RUN", "12"))

DEFAULT_COUNTRY = env("DEFAULT_COUNTRY", "in").lower()
DEFAULT_CURRENCY = env("DEFAULT_CURRENCY", "INR").upper()

COUNTRY_CURRENCY = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}

# Units per 1 USD. APPROXIMATE static rates (Dec 2026); edit before client use.
FX_PER_USD = {
    "USD": 1.0, "INR": 93.0, "GBP": 0.75, "EUR": 0.89, "AUD": 1.45, "CAD": 1.40,
    "SGD": 1.30, "NZD": 1.75, "CHF": 0.83, "PLN": 3.9, "BRL": 5.3, "MXN": 18.0,
    "ZAR": 17.0,
}


def provider() -> str:
    return env("LLM_PROVIDER", "google").lower()


def missing_keys() -> list[str]:
    """Names of required credentials that are not set."""
    llm_key = "OPENAI_API_KEY" if provider() == "openai" else "GOOGLE_API_KEY"
    return [k for k in (llm_key, "ADZUNA_APP_ID", "ADZUNA_APP_KEY") if not env(k)]


def get_llm(fallback: bool = False) -> Any:
    """Return a chat model for the configured provider."""
    if provider() == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=env("OPENAI_MODEL", "gpt-4o-mini"), temperature=0, timeout=60)
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = (env("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite") if fallback
             else env("GEMINI_MODEL", "gemini-3.8-flash"))
    # Gemini 3.x: sampling parameters such as temperature are deliberately not set.
    return ChatGoogleGenerativeAI(model=model, timeout=60, max_retries=2)


def structured_llm(schema: type) -> Any:
    """Schema-constrained model with 3 attempts, plus a fallback model on Gemini."""
    chain = get_llm().with_structured_output(schema).with_retry(stop_after_attempt=3)
    if provider() == "google":
        backup = get_llm(fallback=True).with_structured_output(schema).with_retry(stop_after_attempt=2)
        chain = chain.with_fallbacks([backup])
    return chain


def tool_llm(tools: list) -> Any:
    """Model with tools bound, used by the search step."""
    return get_llm().bind_tools(tools).with_retry(stop_after_attempt=3)
