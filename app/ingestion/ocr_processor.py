"""
This file implements optical character recognition for NEXUS.
It extracts machine-readable text from scanned PDF pages using
local PaddleOCR models and preserves the original page metadata.
"""

from app.utils.lazy import shared_resource
from pathlib import Path
from threading import Lock

from app.ingestion.metadata import DocumentElement
from app.utils.logger import get_logger


logger = get_logger(__name__)

_ocr_lock = Lock()


@shared_resource
def get_ocr_engine():
    """Initialize and reuse the local PaddleOCR engine."""

    # Lazy import avoids loading PaddleOCR when it is not needed
    from paddleocr import PaddleOCR

    logger.info("Initializing PaddleOCR engine")

    engine = PaddleOCR(
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="PP-OCRv5_mobile_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="cpu"
    )

    logger.info("PaddleOCR initialized successfully")

    return engine


def extract_ocr_text(image_path: Path) -> str:
    """Extract recognized text from a local image."""

    if not image_path.exists():
        raise FileNotFoundError(
            f"OCR image not found: {image_path}"
        )

    recognized_lines = []

    with _ocr_lock:

        engine = get_ocr_engine()

        results = engine.predict(
            input=str(image_path)
        )

        for result in results:

            texts = result.get("rec_texts", [])
            scores = result.get("rec_scores", [])

            for index, text in enumerate(texts):

                confidence = (
                    float(scores[index])
                    if index < len(scores)
                    else 0.0
                )

                # Ignore low-confidence OCR predictions
                if confidence >= 0.5 and text.strip():

                    recognized_lines.append(
                        text.strip()
                    )

    return "\n".join(recognized_lines)


def create_ocr_element(
    image_path: Path,
    document_id: str,
    workspace_id: str,
    filename: str,
    page_number: int
) -> DocumentElement | None:
    """Convert OCR output into a standardized document element."""

    text = extract_ocr_text(image_path)

    if not text.strip():
        return None

    return DocumentElement(
        document_id=document_id,
        workspace_id=workspace_id,
        filename=filename,
        page=page_number,
        modality="ocr",
        text=text,
        asset_path=str(image_path),
        metadata={
            "extraction_method": "paddleocr"
        }
    )