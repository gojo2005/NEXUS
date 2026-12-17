"""
This file implements the complete document ingestion pipeline.
It connects PDF parsing, modality-aware chunking and vector
indexing to prepare uploaded documents for NEXUS research.
"""

import asyncio

from collections import Counter
from pathlib import Path
from time import perf_counter

from app.ingestion.pdf_parser import parse_pdf

from app.ingestion.chunking import (
    chunk_document_elements
)

from app.rag.vector_store import (
    add_documents,
    delete_document
)

from app.utils.logger import get_logger


logger = get_logger(__name__)


def ingest_pdf(
    file_path: Path,
    document_id: str,
    workspace_id: str,
    filename: str,
    enable_ocr: bool = True,
    enable_vision: bool = True
) -> dict:
    """Execute the complete PDF ingestion workflow."""

    start_time = perf_counter()

    logger.info(
        "Starting document ingestion"
    )

    # ======================================
    # Step 1: Parse the PDF
    # ======================================

    parsed_document = parse_pdf(
        file_path=file_path,
        document_id=document_id,
        workspace_id=workspace_id,
        filename=filename,
        enable_ocr=enable_ocr,
        enable_vision=enable_vision
    )

    # ======================================
    # Step 2: Generate searchable chunks
    # ======================================

    chunks = chunk_document_elements(
        parsed_document.elements
    )

    if not chunks:

        raise ValueError(
            "No searchable document content was extracted. "
            + "; ".join(parsed_document.warnings)
        )

    # ======================================
    # Step 3: Store embeddings in Qdrant
    # ======================================

    try:

        point_ids = add_documents(
            documents=chunks,
            workspace_id=workspace_id
        )

    except Exception:

        # Attempt to remove partially indexed records
        try:

            delete_document(
                workspace_id=workspace_id,
                document_id=document_id
            )

        except Exception:

            logger.exception(
                "Failed to clean up partial vector records"
            )

        raise

    # ======================================
    # Step 4: Prepare ingestion statistics
    # ======================================

    modality_counts = Counter(
        element.modality
        for element in parsed_document.elements
    )

    indexed_modality_counts = Counter(
        chunk["modality"]
        for chunk in chunks
    )

    elapsed_time = perf_counter() - start_time

    result = {
        "document_id": document_id,
        "workspace_id": workspace_id,
        "filename": filename,

        "total_pages": parsed_document.total_pages,

        "total_elements": len(
            parsed_document.elements
        ),

        "total_chunks": len(point_ids),

        "modalities": dict(modality_counts),

        "indexed_modalities": dict(
            indexed_modality_counts
        ),

        "warnings": parsed_document.warnings,

        "ingestion_time_seconds": round(
            elapsed_time, 3
        ),

        "status": (
            "partial"
            if parsed_document.warnings
            else "completed"
        )
    }

    logger.info(
        "Document ingestion completed in %.3f seconds",
        elapsed_time
    )

    return result


async def aingest_pdf(
    file_path: Path,
    document_id: str,
    workspace_id: str,
    filename: str,
    enable_ocr: bool = True,
    enable_vision: bool = True
) -> dict:
    """Run synchronous document ingestion in a worker thread."""

    return await asyncio.to_thread(
        ingest_pdf,
        file_path=file_path,
        document_id=document_id,
        workspace_id=workspace_id,
        filename=filename,
        enable_ocr=enable_ocr,
        enable_vision=enable_vision
    )