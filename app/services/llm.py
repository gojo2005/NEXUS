"""
This file manages centralized LLM integration for NEXUS.
It creates reusable Groq and Gemini model instances so that
all specialized agents can access configured AI models.
"""

from functools import lru_cache

from langchain_groq import ChatGroq
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import settings


@lru_cache(maxsize=1)
def get_text_llm() -> ChatGroq:
    """Create and return the Groq text-based LLM."""

    api_key = settings.GROQ_API_KEY.get_secret_value()

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing from the .env file."
        )

    return ChatGroq(
        model=settings.GROQ_MODEL,
        api_key=api_key,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
        timeout=settings.REQUEST_TIMEOUT,
        max_retries=2
    )


def get_vision_llm() -> "ChatGroq | ChatGoogleGenerativeAI":
    """Select the configured vision client independently of text generation."""
    if settings.VISION_PROVIDER == "gemini":
        return get_gemini_llm()
    return _groq_vision(settings.GROQ_VISION_MODEL)


@lru_cache(maxsize=1)
def _groq_vision(model: str) -> ChatGroq:
    api_key = settings.GROQ_API_KEY.get_secret_value()
    if not api_key:
        raise ValueError("GROQ_API_KEY is required for Groq vision.")
    return ChatGroq(
        model=model,
        api_key=api_key,
        reasoning_effort="none" if model == "qwen/qwen3.8-27b" else None,
        max_tokens=min(settings.VISION_MAX_OUTPUT_TOKENS, settings.LLM_MAX_TOKENS),
        timeout=30,
        max_retries=0
    )


@lru_cache(maxsize=1)
def get_gemini_llm() -> "ChatGoogleGenerativeAI":
    """Create and return the Gemini multimodal LLM."""

    api_key = settings.GOOGLE_API_KEY.get_secret_value()

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing from the .env file."
        )

    # Gemini 3.5 Flash-Lite uses fixed sampling defaults.
    # Therefore, we do not specify a custom temperature.

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.GEMINI_MODEL,
        google_api_key=api_key,
        max_output_tokens=min(settings.VISION_MAX_OUTPUT_TOKENS, settings.LLM_MAX_TOKENS),
        timeout=30,
        max_retries=0
    )
