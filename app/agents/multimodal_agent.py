"""
This file implements the Multimodal Research Agent of NEXUS.
It analyzes relevant document images using the existing vision
service and converts visual descriptions into research evidence.
"""

from pathlib import Path
from time import perf_counter

from app.agents.models import (
    ResearchTask,
    ResearchEvidence,
    AgentResult
)

from app.services.vision import describe_image

from app.utils.logger import get_logger


logger = get_logger(__name__)

MAX_VISUAL_EVIDENCE = 3

MAX_DESCRIPTION_LENGTH = 6000


def run_multimodal_agent(
    task: ResearchTask,
    visual_sources: list[dict]
) -> AgentResult:
    """Execute a delegated visual research task."""

    start_time = perf_counter()

    evidence = []
    errors = []
    seen_images = set()

    logger.info(
        "Multimodal Research Agent started: %s",
        task.task_id
    )

    # ==========================================
    # Step 1: Validate available visual sources
    # ==========================================

    if not visual_sources:

        errors.append(
            "No relevant visual sources available."
        )

    # ==========================================
    # Step 2: Process selected document images
    # ==========================================

    for source in visual_sources:

        if len(evidence) >= MAX_VISUAL_EVIDENCE:
            break

        try:

            description = source.get("description")
            if not description:
                image_path = Path(source.get("image_path") or "")
                if not image_path.is_file():
                    errors.append("Visual source file not found.")
                    continue
                image_key = str(image_path.resolve())
                if image_key in seen_images:
                    continue
                seen_images.add(image_key)
                description = describe_image(image_path)

            if (
                not isinstance(description, str)
                or not description.strip()
            ):

                errors.append(
                    "Vision service returned no description."
                )

                continue

            # ==========================================
            # Step 5: Preserve document metadata
            # ==========================================

            filename = (
                source.get("filename")
                or "Uploaded document"
            )

            page = source.get("page")

            modality = source.get(
                "modality", "image"
            )

            source_type = (
                "chart"
                if modality == "chart"
                else "image"
            )

            # ==========================================
            # Step 6: Create visual evidence
            # ==========================================

            evidence.append(

                ResearchEvidence(
                    source_type=source_type,
                    title=f"Visual evidence from {filename}",
                    content=description[
                        :MAX_DESCRIPTION_LENGTH
                    ],
                    document_id=source.get(
                        "document_id"
                    ),
                    filename=filename,
                    page=page,
                    metadata={
                        "task_id": task.task_id,
                        "modality": modality,
                        "analysis_type": (
                            "visual_description"
                        ),
                        "from_index": bool(source.get("description"))
                    }
                )
            )

        except Exception as error:

            logger.warning(
                "Visual analysis failed: %s",
                type(error).__name__
            )

            errors.append(
                f"Visual analysis: "
                f"{type(error).__name__}"
            )

    # ==========================================
    # Step 7: Determine execution status
    # ==========================================

    if not evidence:

        status = "failed"

        if not errors:
            errors.append(
                "No visual evidence collected."
            )

    elif errors:

        status = "partial"

    else:

        status = "completed"

    elapsed_time = perf_counter() - start_time

    logger.info(
        "Multimodal Agent collected %s sources "
        "in %.3f seconds",
        len(evidence),
        elapsed_time
    )

    return AgentResult(
        task_id=task.task_id,
        agent="multimodal",
        query=task.query,
        status=status,
        evidence=evidence,
        summary=(
            f"Collected {len(evidence)} "
            "visual evidence sources."
        ),
        errors=errors,
        execution_time_seconds=round(
            elapsed_time, 3
        )
    )