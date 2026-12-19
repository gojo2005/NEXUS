"""
This file implements cross-encoder reranking for NEXUS.
It jointly evaluates each query-document pair using a BGE
reranker to improve the relevance of retrieved candidates.
"""

from app.utils.lazy import shared_resource
from threading import Lock

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

from app.config import settings
from app.utils.logger import get_logger


logger = get_logger(__name__)

_reranker_lock = Lock()


@shared_resource
def get_reranker() -> "CrossEncoder":
    """Load and cache the cross-encoder reranking model."""

    logger.info(
        "Loading reranker model: %s",
        settings.RERANKER_MODEL
    )

    from sentence_transformers import CrossEncoder

    model = CrossEncoder(
        settings.RERANKER_MODEL,
        max_length=512,
        device="cpu"
    )

    logger.info(
        "Reranker model loaded successfully"
    )

    return model


def rerank_documents(
    query: str,
    documents: list[dict],
    top_k: int | None = None
) -> list[dict]:
    """Rerank retrieved documents using a cross-encoder."""

    if not documents:
        return []

    query = query.strip()

    if not query:
        raise ValueError(
            "Reranking query cannot be empty."
        )

    limit = (
        settings.RERANK_TOP_K
        if top_k is None
        else top_k
    )

    if limit < 1:
        raise ValueError(
            "top_k must be positive."
        )

    # Create query-document pairs
    pairs = [
        (
            query,
            document["text"]
        )
        for document in documents
    ]

    # Perform batched cross-encoder inference
    with _reranker_lock:

        model = get_reranker()

        scores = model.predict(
            pairs,
            batch_size=settings.RERANK_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True
        )

    ranked_documents = []

    for document, score in zip(
        documents,
        scores,
        strict=True
    ):

        ranked_documents.append({
            **document,
            "rerank_score": float(score)
        })

    # Sort documents by cross-encoder relevance
    ranked_documents.sort(
        key=lambda document: document["rerank_score"],
        reverse=True
    )

    # Retain only the best candidates
    results = ranked_documents[:limit]

    for rank, document in enumerate(
        results,
        start=1
    ):
        document["rerank_rank"] = rank

    logger.info(
        "Reranked %s candidates and retained %s chunks",
        len(documents),
        len(results)
    )

    return results