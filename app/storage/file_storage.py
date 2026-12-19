"""
This file manages original document storage for NEXUS.
It saves uploaded PDFs safely, calculates content fingerprints,
and removes document-specific files when cleanup is required.
"""

import hashlib
import shutil
from typing import BinaryIO

from pathlib import Path
from uuid import UUID

from app.config import settings


def validate_document_id(document_id: str) -> str:
    """Ensure that document IDs are valid UUIDs."""

    return str(UUID(document_id))


def calculate_file_hash(content: bytes | BinaryIO) -> str:
    """Generate a SHA-256 fingerprint of file content."""

    if isinstance(content, bytes):
        return hashlib.sha256(content).hexdigest()
    content.seek(0)
    digest = hashlib.file_digest(content, "sha256")
    content.seek(0)
    return digest.hexdigest()


def save_pdf(
    content: bytes | BinaryIO,
    document_id: str
) -> Path:
    """Save an uploaded PDF in its dedicated directory."""

    document_id = validate_document_id(document_id)

    if isinstance(content, bytes):
        size, header = len(content), content[:1024]
    else:
        size = content.seek(0, 2)
        content.seek(0)
        header = content.read(1024)
        content.seek(0)

    if not size:
        raise ValueError("Uploaded file is empty.")

    maximum_size = (
        settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    )

    if size > maximum_size:
        raise ValueError(
            "Uploaded file exceeds the maximum size limit."
        )

    # Check the PDF signature
    if b"%PDF-" not in header:
        raise ValueError("Invalid PDF file.")

    directory = (
        settings.DOCUMENTS_DIR / document_id
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = directory / "original.pdf"

    temporary_path = directory / "original.tmp"

    try:
        if isinstance(content, bytes):
            temporary_path.write_bytes(content)
        else:
            with temporary_path.open("wb") as output:
                shutil.copyfileobj(content, output, length=256 * 1024)
        temporary_path.replace(file_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return file_path


def delete_document_files(
    document_id: str
) -> None:
    """Remove original PDF and extracted document assets."""

    document_id = validate_document_id(document_id)

    directories = [
        settings.DOCUMENTS_DIR / document_id,
        settings.IMAGES_DIR / document_id,
        settings.TABLES_DIR / document_id
    ]

    for directory in directories:

        if directory.exists():

            shutil.rmtree(directory)