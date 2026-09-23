from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Loaded once at import: resolve_llm() must read the live environment, not
# re-apply .env over values a caller (or a test) has set.
load_dotenv()

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def resolve_llm(model: str | None = None, base_url: str | None = None,
                api_key: str | None = None, getenv=os.getenv) -> tuple[str | None, str, str | None]:
    """
    (model, base_url, api_key) for an OpenAI-compatible endpoint.

    Explicit arguments win. Otherwise LLM_BASE_URL decides which env vars
    apply: a local/self-hosted endpoint (Ollama, vLLM, ...) uses LLM_MODEL /
    LLM_API_KEY only, so a GROQ_MODEL left in .env can never be sent to it;
    the Groq default uses GROQ_* first. Ollama ignores the key but the client
    requires one, hence the 'ollama' placeholder.

    `getenv` defaults to os.getenv; pass a different lookup (e.g. one that
    also checks Streamlit's st.secrets) to resolve from another source with
    the same precedence — this is the single place that precedence is
    defined, so every caller (CLI, QueryEngine/IFCAgent, Streamlit) agrees.
    """
    base_url = base_url or getenv("LLM_BASE_URL") or GROQ_BASE_URL
    if base_url.rstrip("/") != GROQ_BASE_URL:
        return (model or getenv("LLM_MODEL"), base_url,
                api_key or getenv("LLM_API_KEY") or "ollama")
    return (model or getenv("GROQ_MODEL") or getenv("LLM_MODEL"), base_url,
            api_key or getenv("GROQ_API_KEY") or getenv("LLM_API_KEY"))


@dataclass(frozen=True)
class Config:
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    neo4j_database: str
    llm_model: str
    llm_base_url: str
    llm_api_key: str

    @classmethod
    def from_env(cls, getenv=os.getenv) -> "Config":
        load_dotenv()
        llm_model, llm_base_url, llm_api_key = resolve_llm(getenv=getenv)
        return cls(
            neo4j_uri=getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=getenv("NEO4J_USER", "neo4j"),
            neo4j_password=getenv("NEO4J_PASSWORD", ""),
            neo4j_database=getenv("NEO4J_DATABASE", "neo4j"),
            llm_model=llm_model or "",
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key or "",
        )
