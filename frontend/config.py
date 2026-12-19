"""Public connection settings for the independent backend."""

import os
from urllib.parse import urlsplit

import httpx


def web_url(value: str) -> bool:
    if not value or any(c.isspace() or not c.isprintable() or c == "\\" for c in value):
        return False
    try:
        url = urlsplit(value)
        return bool(
            url.scheme in {"http", "https"} and url.hostname
            and url.username is None and url.port != 0
        )
    except ValueError:
        return False


def base_url(value: str) -> str:
    value = value.strip().rstrip("/")
    if not web_url(value) or "?" in value or "#" in value:
        raise ValueError("Enter an HTTP or HTTPS address without credentials, query or fragment.")
    return value


DEFAULT_URL = "http://127.0.0.1:8000"
BACKEND = os.getenv("NEXUS_API_URL", DEFAULT_URL)
try:
    REMOTE = urlsplit(base_url(BACKEND)).hostname not in {"localhost", "127.0.0.1", "::1"}
except ValueError:
    REMOTE = True  # Fail closed on invalid deployment configuration.
REQUIRE_TOKEN = REMOTE or os.getenv("NEXUS_REQUIRE_TOKEN") == "1"
TIMEOUT = httpx.Timeout(100 if REMOTE else 30, connect=10)
PROCESS_TIMEOUT = httpx.Timeout(1200, connect=5)
STREAM_TIMEOUT = httpx.Timeout(120 if REMOTE else 90, connect=10)
