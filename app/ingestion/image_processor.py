"""
This file extracts and stores visual content from NEXUS PDFs.
It preserves embedded images and rendered page visuals so
multimodal agents can analyze their original visual evidence.
"""

from pathlib import Path
from uuid import uuid4

import pymupdf

from app.config import settings
from app.ingestion.metadata import DocumentElement
from app.utils.logger import get_logger


logger = get_logger(__name__)


# Ignore very small images such as decorative icons
MIN_IMAGE_WIDTH = 100
MIN_IMAGE_HEIGHT = 100


def extract_image_elements(
    page: pymupdf.Page,
    document_id: str,
    workspace_id: str,
    filename: str
) -> list[DocumentElement]:
    """Extract embedded raster images from a PDF page."""

    output_directory = (
        settings.IMAGES_DIR / document_id
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    elements = []

    seen_xrefs = set()

    # get_images() also lists unused PDF resources, which can consume the budget.
    for image in page.get_image_info(xrefs=True):
        xref = image["xref"]
        if not xref:  # Inline images are handled by the page renderer.
            continue

        # Avoid repeated extraction on the same page
        if xref in seen_xrefs:
            continue

        seen_xrefs.add(xref)

        try:

            image_data = page.parent.extract_image(
                xref
            )

            if not image_data:
                continue

            width = image_data["width"]
            height = image_data["height"]

            if (
                width < MIN_IMAGE_WIDTH
                or height < MIN_IMAGE_HEIGHT
            ):
                continue

            image_id = str(uuid4())

            extension = image_data["ext"]

            image_path = (
                output_directory
                / f"{image_id}.{extension}"
            )

            image_path.write_bytes(
                image_data["image"]
            )

            bbox = tuple(image["bbox"])

            elements.append(
                DocumentElement(
                    element_id=image_id,
                    document_id=document_id,
                    workspace_id=workspace_id,
                    filename=filename,
                    page=page.number + 1,
                    modality="image",

                    # Temporary description until vision analysis
                    text=(
                        f"Embedded image on page "
                        f"{page.number + 1} "
                        f"of {filename}"
                    ),

                    asset_path=str(image_path),
                    bbox=bbox,

                    metadata={
                        "width": width,
                        "height": height,
                        "xref": xref,
                        "visual_analyzed": False
                    }
                )
            )

        except Exception as error:

            logger.warning(
                "Image extraction failed on page %s: %s",
                page.number + 1,
                type(error).__name__
            )

    return elements


def render_page_image(
    page: pymupdf.Page,
    document_id: str,
    dpi: int = 150
) -> Path:
    """Render a complete PDF page as a reusable image."""

    output_directory = (
        settings.IMAGES_DIR / document_id
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    image_path = (
        output_directory
        / f"page_{page.number + 1}_{dpi}dpi.png"
    )

    # Reuse an existing rendered page
    if image_path.exists():
        return image_path

    pixmap = page_pixmap(page, dpi)

    pixmap.save(str(image_path))

    return image_path


def page_pixmap(page: pymupdf.Page, dpi: int) -> pymupdf.Pixmap:
    """Bound the longest edge even on poster-sized PDF pages."""
    scale = min(dpi / 72, 4096 / max(page.rect.width, page.rect.height, 1))
    return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)


def has_vector_graphics(page: pymupdf.Page, table_regions=()) -> bool:
    """Look for diagram paths outside tables, including multi-segment paths."""
    tables = [pymupdf.Rect(box) + (-2, -2, 2, 2) for box in table_regions]
    bounds = pymupdf.Rect()
    segments = 0
    for drawing in page.get_drawings():
        rect = drawing["rect"] + (-0.5, -0.5, 0.5, 0.5)
        if any(table.contains(rect) for table in tables):
            continue
        if max(rect.width, rect.height) < 5:
            continue
        bounds |= rect
        segments += len(drawing["items"])
        if segments >= 3 and bounds.width >= 40 and bounds.height >= 25:
            return True
    return False
