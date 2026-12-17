"""
This file coordinates complete PDF parsing for NEXUS.
It detects and extracts text, tables, images and scanned content,
then combines them into standardized document elements.
"""

from hashlib import file_digest
from pathlib import Path

import pymupdf

from app.ingestion.metadata import (
    DocumentElement,
    ParsedDocument
)

from app.ingestion.text_processor import (
    extract_text_elements
)

from app.ingestion.table_processor import (
    extract_table_elements
)

from app.ingestion.image_processor import (
    extract_image_elements,
    render_page_image,
    has_vector_graphics
)

from app.ingestion.ocr_processor import (
    create_ocr_element
)

from app.services.vision import describe_image
from app.utils.logger import get_logger


logger = get_logger(__name__)

MIN_NATIVE_TEXT_LENGTH = 40

MAX_PDF_PAGES = 300

MAX_VISUAL_ANALYSES = 8


def parse_pdf(
    file_path: Path,
    document_id: str,
    workspace_id: str,
    filename: str,
    enable_ocr: bool = True,
    enable_vision: bool = True
) -> ParsedDocument:
    """Extract multimodal content from a PDF document."""

    if not file_path.exists():

        raise FileNotFoundError(
            "PDF file does not exist."
        )

    elements = []
    warnings = []

    descriptions: dict[bytes, str | None] = {}


    with pymupdf.open(str(file_path)) as pdf:

        if not pdf.is_pdf:

            raise ValueError(
                "The uploaded file is not a valid PDF."
            )

        if pdf.needs_pass:

            raise ValueError(
                "Password-protected PDFs are not supported."
            )

        total_pages = len(pdf)

        if total_pages == 0:

            raise ValueError(
                "The PDF contains no pages."
            )

        if total_pages > MAX_PDF_PAGES:

            raise ValueError(
                f"PDF exceeds the {MAX_PDF_PAGES}-page limit."
            )

        for page in pdf:

            page_number = page.number + 1

            logger.info(
                "Processing page %s of %s",
                page_number,
                total_pages
            )

            # ======================================
            # Step 1: Extract structured tables
            # ======================================

            try:

                table_elements = extract_table_elements(
                    page=page,
                    document_id=document_id,
                    workspace_id=workspace_id,
                    filename=filename
                )

            except Exception as error:

                table_elements = []

                warnings.append(
                    f"Table extraction failed on page "
                    f"{page_number}: {type(error).__name__}"
                )

            elements.extend(table_elements)

            table_regions = [
                element.bbox
                for element in table_elements
                if element.bbox is not None
            ]

            # ======================================
            # Step 2: Extract native text
            # ======================================

            text_elements = extract_text_elements(
                page=page,
                document_id=document_id,
                workspace_id=workspace_id,
                filename=filename,
                excluded_regions=table_regions
            )

            elements.extend(text_elements)

            native_text = page.get_text("text")

            native_length = len(
                "".join(native_text.split())
            )

            scanned_page = (
                native_length < MIN_NATIVE_TEXT_LENGTH
                and not table_elements
            )

            # ======================================
            # Step 3: OCR for potential scanned pages
            # ======================================

            if scanned_page and enable_ocr:

                try:

                    rendered_image = render_page_image(
                        page=page,
                        document_id=document_id,
                        dpi=200
                    )

                    ocr_element = create_ocr_element(
                        image_path=rendered_image,
                        document_id=document_id,
                        workspace_id=workspace_id,
                        filename=filename,
                        page_number=page_number
                    )

                    if ocr_element is not None:

                        elements.append(ocr_element)

                    else:

                        warnings.append(
                            f"No OCR text recovered from "
                            f"page {page_number}."
                        )

                except Exception as error:

                    warnings.append(
                        f"OCR failed on page {page_number}: "
                        f"{type(error).__name__}"
                    )

            # ======================================
            # Step 4: Extract embedded images
            # ======================================

            # Sparse native text is an OCR signal, not a reason to skip figures.
            image_elements = []
            try:
                image_elements = extract_image_elements(
                    page, document_id, workspace_id, filename
                )
                inline = any(
                    not image["xref"] and max(image["width"], image["height"]) >= 100
                    for image in page.get_image_info(xrefs=True)
                )
                if inline or has_vector_graphics(page, table_regions):
                    rendered_image = render_page_image(page, document_id, dpi=150)
                    image_elements.insert(0, DocumentElement(
                        document_id=document_id,
                        workspace_id=workspace_id,
                        filename=filename,
                        page=page_number,
                        modality="image",
                        text="Rendered page visual",
                        asset_path=str(rendered_image),
                        metadata={"visual_analyzed": False, "visual_type": "rendered_page"}
                    ))
            except Exception as error:
                warnings.append(f"Figure extraction failed on page {page_number}: "
                                f"{type(error).__name__}")

            for element in image_elements:

                if enable_vision and element.asset_path:
                    try:
                        asset = Path(element.asset_path)
                        with asset.open("rb") as stream:
                            key = file_digest(stream, "sha256").digest()

                        # Reused graphics should cost at most one attempt per PDF,
                        # even if a provider timed out on the first occurrence.
                        if key not in descriptions and len(descriptions) < MAX_VISUAL_ANALYSES:
                            descriptions[key] = None
                            description = describe_image(asset)
                            if not description.strip():
                                raise ValueError("Empty vision response.")
                            descriptions[key] = description

                        if description := descriptions.get(key):
                            element.text = description
                            element.metadata["visual_analyzed"] = True
                    except Exception as error:
                        warnings.append(
                            f"Vision analysis unavailable on page {page_number}: "
                            f"{type(error).__name__}"
                        )

                elements.append(element)

    if enable_vision and any(
        element.modality in ("image", "chart")
        and not element.metadata.get(
            "visual_analyzed", False
        )
        for element in elements
    ):

        warnings.append(
            "Some visual elements were preserved but "
            "could not be analyzed."
        )

    logger.info(
        "PDF parsing completed with %s elements",
        len(elements)
    )

    return ParsedDocument(
        document_id=document_id,
        workspace_id=workspace_id,
        filename=filename,
        total_pages=total_pages,
        elements=elements,
        warnings=warnings
    )