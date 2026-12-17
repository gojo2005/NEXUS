
"""
This file extracts readable text from public webpages for NEXUS.
It fetches HTML, removes unnecessary webpage elements and
returns bounded text content for deeper web research.
"""

import asyncio
import ipaddress
import socket

from urllib.parse import urlparse

import httpx

from bs4 import BeautifulSoup
from langchain_core.tools import tool

from app.config import settings
from app.utils.logger import get_logger


logger = get_logger(__name__)

MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024
MAX_CONTENT_LENGTH = 12000


def validate_public_url(url: str) -> None:
    """Reject unsupported URLs and non-public network addresses."""

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are supported.")

    if not parsed.hostname:
        raise ValueError("Invalid URL hostname.")

    if parsed.username or parsed.password:
        raise ValueError("URLs containing credentials are not allowed.")

    if parsed.port not in (None, 80, 443):
        raise ValueError("Unsupported network port.")

    addresses = socket.getaddrinfo(
        parsed.hostname,
        parsed.port or (
            443 if parsed.scheme == "https" else 80
        )
    )

    if not addresses:
        raise ValueError("Hostname could not be resolved.")

    for address in addresses:

        ip = ipaddress.ip_address(address[4][0])

        if not ip.is_global:
            raise ValueError(
                "Private or restricted network addresses are blocked."
            )


@tool
async def scrape_webpage(url: str) -> dict:
    """Extract readable text from a publicly accessible webpage."""

    try:
        # DNS resolution is blocking, so run it in a worker thread
        await asyncio.to_thread(validate_public_url, url)

        async with httpx.AsyncClient(
            timeout=settings.REQUEST_TIMEOUT,
            follow_redirects=False,
            trust_env=False,
            headers={
                "User-Agent": "NEXUS-Research-Assistant/1.0"
            }
        ) as client:

            async with client.stream("GET", url) as response:

                response.raise_for_status()

                content_type = response.headers.get(
                    "content-type", ""
                )

                if "text/html" not in content_type.lower():
                    raise ValueError(
                        "Only HTML webpages are supported."
                    )

                content = bytearray()

                async for chunk in response.aiter_bytes():

                    if len(content) + len(chunk) > MAX_DOWNLOAD_BYTES:
                        raise ValueError(
                            "Webpage exceeds the download size limit."
                        )

                    content.extend(chunk)

        soup = BeautifulSoup(bytes(content), "html.parser")

        # Remove elements that are generally irrelevant to research
        for element in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "noscript"
        ]):
            element.decompose()

        title = (
            soup.title.get_text(strip=True)
            if soup.title
            else url
        )

        main_content = (
            soup.find("article")
            or soup.find("main")
            or soup.body
            or soup
        )

        text = main_content.get_text(
            separator=" ",
            strip=True
        )

        text = " ".join(text.split())

        return {
            "title": title,
            "content": text[:MAX_CONTENT_LENGTH],
            "url": url,
            "source_type": "webpage"
        }

    except Exception as error:

        logger.warning(
            "Webpage extraction failed: %s",
            type(error).__name__
        )

        return {
            "url": url,
            "source_type": "webpage",
            "error": "Unable to extract webpage content."
        }
