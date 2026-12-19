
"""
This file provides centralized logging utilities for NEXUS.
It standardizes application logs so that research operations,
warnings and errors can be monitored and debugged easily.
"""

import logging

from app.config import settings


class SecretSafeFormatter(logging.Formatter):
    """Redact configured credentials, including in formatted exception traces."""

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        for secret in (
            settings.GROQ_API_KEY, settings.GOOGLE_API_KEY,
            settings.OPENROUTER_API_KEY, settings.NEXUS_API_TOKEN
        ):
            value = secret.get_secret_value()
            if value:
                message = message.replace(value, "[redacted]")
        return message


def configure_logging() -> None:
    """Configure application-wide logging."""

    if logging.getLogger().handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(SecretSafeFormatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logging.basicConfig(level=settings.LOG_LEVEL, handlers=[handler])


def get_logger(name: str) -> logging.Logger:
    """Return a named logger for an application module."""

    configure_logging()

    return logging.getLogger(name)
