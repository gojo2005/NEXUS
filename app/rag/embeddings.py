
"""
This file implements local embedding generation for NEXUS.
It converts documents and search queries into normalized vectors
using BGE for semantic similarity search and dense retrieval.
"""

from functools import lru_cache
from threading import Lock

from sentence_transformers import SentenceTransformer

from app.config import settings
from app.utils.logger import get_logger


logger = get_logger(__name__)

# Protect model inference during concurrent requests
_embedding_lock = Lock()

# Retrieval instruction recommended for BGE queries
QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the BGE embedding model."""

    logger.info(
        "Loading embedding model: %s",
        settings.EMBEDDING_MODEL
    )

    model = SentenceTransformer(
        settings.EMBEDDING_MODEL,
        device="cpu"
    )

    logger.info("Embedding model loaded successfully")

    return model


def get_embedding_dimension() -> int:
    """Return the dimensionality of generated embeddings."""

    dimension = (
        get_embedding_model()
        .get_embedding_dimension()
    )

    if dimension is None:
        raise RuntimeError(
            "Unable to determine embedding dimension."
        )

    return int(dimension)


def embed_documents(
    texts: list[str]
) -> list[list[float]]:
    """Convert multiple document texts into dense embeddings."""

    if not texts:
        return []

    if any(not text.strip() for text in texts):
        raise ValueError(
            "Document text cannot be empty."
        )

    with _embedding_lock:

        model = get_embedding_model()

        embeddings = model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )

    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    """Generate a normalized embedding for a search query."""

    query = query.strip()

    if not query:
        raise ValueError(
            "Search query cannot be empty."
        )

    # BGE uses an instruction prefix for retrieval queries.
    # Document passages are embedded without this prefix.
    formatted_query = QUERY_PREFIX + query

    with _embedding_lock:

        model = get_embedding_model()

        embedding = model.encode(
            formatted_query,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )

    return embedding.tolist()
