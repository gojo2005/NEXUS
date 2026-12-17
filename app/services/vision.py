"""
This file implements visual understanding for NEXUS using Groq, free OpenRouter models or Gemini.
It prepares local images, requests searchable visual descriptions,
and caches successful results to avoid repeated API calls.
"""

import base64
import hashlib
import json
import math
import time
from email.utils import parsedate_to_datetime
from io import BytesIO
from pathlib import Path
from threading import RLock

import httpx
from groq import APIConnectionError, APITimeoutError
from langchain_core.messages import HumanMessage
from PIL import Image

from app.config import settings
from app.services.openrouter_vision import OpenRouterVision
from app.services.llm import get_gemini_llm, get_vision_llm
from app.prompts.multimodal import VISUAL_ANALYSIS_PROMPT
from app.utils.logger import get_logger


logger = get_logger(__name__)

# Each fallback re-enters the cache with its own provider and model key.
_vision_lock = RLock()

MAX_IMAGE_DIMENSION = 1600


# Protected by _vision_lock. A long Retry-After must also cover later images.
_next_request: dict[str, float] = {}


class VisionCooldownError(RuntimeError):
    """The provider requested a delay longer than our blocking budget."""


def _retry_after(headers) -> float | None:
    value = headers.get("retry-after") or headers.get("Retry-After")
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            seconds = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


def _invoke(model, message: HumanMessage, provider: str):
    """Pace provider calls, charging waits against one per-image budget."""
    budget = settings.VISION_MAX_WAIT
    for attempt in range(settings.VISION_MAX_RETRIES + 1):
        wait = _next_request.get(provider, 0) - time.monotonic()
        if wait > budget:
            raise VisionCooldownError("Vision provider cooling down.")
        if wait > 0:
            time.sleep(wait)
            budget -= wait
        _next_request[provider] = time.monotonic() + settings.VISION_MIN_INTERVAL
        try:
            return model.invoke([message])
        except Exception as error:
            response = getattr(error, "response", None)
            status = (getattr(error, "status_code", None) or getattr(response, "status_code", None)
                      or getattr(error, "code", None))
            # A read timeout may follow a billable generation. Avoid replaying
            # an ambiguous submission, but allow the configured fallback.
            transient = isinstance(error, (APIConnectionError, httpx.ConnectError)) and not isinstance(
                error, APITimeoutError
            )
            if status not in (408, 429, 500, 502, 503, 504) and not transient:
                raise
            delay = _retry_after(getattr(response, "headers", None) or {})
            if delay is None:
                delay = 2 ** (attempt + 1)
            _next_request[provider] = max(_next_request[provider], time.monotonic() + delay)
            logger.warning("Vision %s | %s | HTTP %s | attempt %d | cooldown %.2fs",
                           provider, type(error).__name__, status if isinstance(status, int) else "-",
                           attempt + 1, delay)
            if attempt == settings.VISION_MAX_RETRIES or delay > budget:
                raise


def prepare_image(image_path: Path) -> bytes:
    """Resize and convert an image into JPEG bytes."""

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        image.thumbnail(
            (
                MAX_IMAGE_DIMENSION,
                MAX_IMAGE_DIMENSION
            )
        )

        buffer = BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=85
        )

        return buffer.getvalue()


def _model_name(provider: str) -> str:
    return {
        "groq": settings.GROQ_VISION_MODEL,
        "openrouter": settings.OPENROUTER_VISION_MODEL,
        "gemini": settings.GEMINI_MODEL,
    }[provider]


def get_cache_path(image_bytes: bytes, provider: str | None = None) -> Path:
    """Generate a cache path based on image and model content."""

    cache_directory = (
        settings.IMAGES_DIR / "_vision_cache"
    )

    cache_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    provider = provider or settings.VISION_PROVIDER
    model = _model_name(provider)
    fingerprint = hashlib.sha256(
        image_bytes
        + f"\0{provider}\0{model}\0".encode()
        + VISUAL_ANALYSIS_PROMPT.encode()
    ).hexdigest()

    return cache_directory / f"{fingerprint}.json"


def extract_response_text(content) -> str:
    """Extract text from different LLM response formats."""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):

        return "\n".join(
            block if isinstance(block, str) else block["text"]
            for block in content
            if isinstance(block, str) or (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )
        ).strip()

    return ""


def describe_image(image_path: Path) -> str:
    """Generate or reuse a searchable visual description."""

    image_bytes = prepare_image(image_path)

    return _describe(image_bytes, settings.VISION_PROVIDER)


def _describe(image_bytes: bytes, provider: str) -> str:
    cache_path = get_cache_path(image_bytes, provider)
    with _vision_lock:

        # Reuse successful descriptions across application restarts
        if cache_path.exists():

            try:

                cached = json.loads(
                    cache_path.read_text(
                        encoding="utf-8"
                    )
                )

                description = cached.get(
                    "description", ""
                )

                if isinstance(description, str) and description.strip():

                    logger.info(
                        "Using cached visual description"
                    )

                    return description

            except (OSError, ValueError, AttributeError):
                pass

        encoded_image = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": VISUAL_ANALYSIS_PROMPT
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": (
                            "data:image/jpeg;base64,"
                            + encoded_image
                        )
                    }
                }
            ]
        )

        try:
            if provider == "openrouter":
                model = OpenRouterVision()
            elif provider == "gemini":
                model = get_gemini_llm()
            else:
                model = get_vision_llm()
            response = _invoke(model, message, provider)
            description = extract_response_text(response.content)
            if not description:
                raise RuntimeError("Vision model returned no description.")
        except Exception as error:
            if provider == "groq" and settings.VISION_OPENROUTER_FALLBACK and settings.OPENROUTER_API_KEY:
                fallback = "openrouter"
            elif provider in {"groq", "openrouter"} and settings.VISION_GEMINI_FALLBACK:
                fallback = "gemini"
            else:
                raise
            logger.warning("%s vision unavailable (%s), trying %s.", provider, type(error).__name__, fallback)
            return _describe(image_bytes, fallback)

        # Cache only successful responses
        try:
            metadata = response.response_metadata if provider == "openrouter" else {}
            _store_description(cache_path, provider, description, metadata)
        except OSError:
            logger.warning("Unable to cache visual description.")
        return description


def _store_description(cache_path: Path, provider: str, description: str, metadata: dict) -> None:
    temporary_path = cache_path.with_suffix(
        ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            {
                "provider": provider,
                "requested_model": _model_name(provider),
                "model": metadata.get("model_name") or _model_name(provider),
                "upstream_provider": metadata.get("upstream_provider"),
                "description": description
            },
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temporary_path.replace(cache_path)
