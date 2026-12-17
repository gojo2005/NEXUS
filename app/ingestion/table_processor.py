"""
This file implements structured table extraction for NEXUS.
It detects PDF tables, preserves their row-column relationships,
and stores both searchable Markdown and original CSV data.
"""

from pathlib import Path
from uuid import uuid4

import pandas as pd
import pymupdf

from app.config import settings
from app.ingestion.metadata import DocumentElement
from app.utils.logger import get_logger


logger = get_logger(__name__)


def extract_table_elements(
    page: pymupdf.Page,
    document_id: str,
    workspace_id: str,
    filename: str
) -> list[DocumentElement]:
    """Extract and preserve tables from a PDF page."""

    elements = []

    # Store tables separately for each document
    output_directory = (
        settings.TABLES_DIR / document_id
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    # Detect tables using PyMuPDF
    detected_tables = page.find_tables()

    for table_index, table in enumerate(
        detected_tables.tables,
        start=1
    ):

        try:

            dataframe = table.to_pandas()

            if dataframe.empty:
                continue

            # Replace missing values
            dataframe = dataframe.fillna("")

            # Normalize column names
            dataframe.columns = [
                str(column)
                for column in dataframe.columns
            ]

            table_id = str(uuid4())

            csv_path = (
                output_directory
                / f"{table_id}.csv"
            )

            # Preserve original structured data
            dataframe.to_csv(
                csv_path,
                index=False,
                encoding="utf-8"
            )

            # Create searchable Markdown representation
            markdown_table = dataframe.to_markdown(
                index=False
            )

            table_text = (
                f"Table {table_index} "
                f"on page {page.number + 1}\n\n"
                f"{markdown_table}"
            )

            elements.append(
                DocumentElement(
                    element_id=table_id,
                    document_id=document_id,
                    workspace_id=workspace_id,
                    filename=filename,
                    page=page.number + 1,
                    modality="table",
                    text=table_text,

                    asset_path=str(csv_path),

                    bbox=tuple(table.bbox),

                    metadata={
                        "table_index": table_index,
                        "rows": len(dataframe),
                        "columns": len(
                            dataframe.columns
                        ),
                        "column_names": list(
                            dataframe.columns
                        )
                    }
                )
            )

        except Exception as error:

            logger.warning(
                "Table extraction failed on page %s: %s",
                page.number + 1,
                type(error).__name__
            )

    return elements