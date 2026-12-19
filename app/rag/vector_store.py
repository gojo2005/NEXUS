
"""
This file manages the Qdrant vector database for NEXUS.
It stores document embeddings and metadata, performs similarity
search, and isolates document retrieval by research workspace.
"""

from app.utils.lazy import shared_resource
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client import models

from app.config import settings
from app.rag.embeddings import (
    embed_documents,
    embed_query,
    get_embedding_dimension
)
from app.utils.logger import get_logger


logger = get_logger(__name__)


@shared_resource
def get_qdrant_client() -> QdrantClient:
    """Create a reusable local Qdrant client."""

    settings.QDRANT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    return QdrantClient(
        path=str(settings.QDRANT_PATH)
    )


@shared_resource
def initialize_collection() -> bool:
    """Create the document collection if it does not exist."""

    client = get_qdrant_client()

    collection_name = settings.QDRANT_COLLECTION

    dimension = get_embedding_dimension()

    if not client.collection_exists(collection_name):

        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=dimension,
                distance=models.Distance.COSINE
            )
        )

        logger.info(
            "Created Qdrant collection: %s",
            collection_name
        )

    else:

        collection = client.get_collection(
            collection_name
        )

        vector_config = (
            collection.config.params.vectors
        )

        if (
            not isinstance(
                vector_config,
                models.VectorParams
            )
            or vector_config.size != dimension
            or vector_config.distance
            != models.Distance.COSINE
        ):
            raise RuntimeError(
                "Existing Qdrant collection is incompatible "
                "with the configured embedding model."
            )

    return True


def workspace_filter(
    workspace_id: str
) -> models.Filter:
    """Build a filter restricting retrieval to one workspace."""

    if not workspace_id or not workspace_id.strip():
        raise ValueError("Workspace ID is required.")

    return models.Filter(
        must=[
            models.FieldCondition(
                key="workspace_id",
                match=models.MatchValue(
                    value=workspace_id
                )
            )
        ]
    )


def add_documents(
    documents: list[dict],
    workspace_id: str
) -> list[str]:
    """Embed and store document chunks in Qdrant."""

    if not documents:
        return []

    workspace_filter(workspace_id)

    initialize_collection()
    client = get_qdrant_client()
    point_ids = []
    # The ingestion pipeline rolls back this document if any upsert fails.
    for start in range(0, len(documents), 64):
        batch = documents[start:start + 64]
        vectors = embed_documents([doc["text"] for doc in batch])
        points = []
        for doc, vector in zip(batch, vectors, strict=True):
            uid = str(uuid4())
            points.append(models.PointStruct(
                id=uid, vector=vector,
                payload={**doc, "chunk_id": uid, "workspace_id": workspace_id}
            ))
            point_ids.append(uid)
        client.upsert(collection_name=settings.QDRANT_COLLECTION, points=points, wait=True)
        del points, vectors

    logger.info("Stored %s document chunks", len(point_ids))
    return point_ids


def search_vectors(
    query: str,
    workspace_id: str,
    top_k: int | None = None
) -> list[dict]:
    """Retrieve semantically similar chunks from a workspace."""

    query_filter = workspace_filter(workspace_id)

    client = get_qdrant_client()
    if not client.collection_exists(settings.QDRANT_COLLECTION):
        return []
    if not client.count(
        collection_name=settings.QDRANT_COLLECTION, count_filter=query_filter
    ).count:
        return []

    initialize_collection()
    query_vector = embed_query(query)

    limit = (
        settings.DENSE_TOP_K
        if top_k is None
        else top_k
    )

    if limit < 1:
        raise ValueError("top_k must be positive.")

    response = client.query_points(
        collection_name=settings.QDRANT_COLLECTION,
        query=query_vector,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
        with_vectors=False
    )

    return [
        {
            **(point.payload or {}),
            "chunk_id": str(point.id),
            "dense_score": float(point.score)
        }
        for point in response.points
    ]


def get_workspace_documents(
    workspace_id: str
) -> list[dict]:
    """Retrieve all stored chunks belonging to a workspace."""

    query_filter = workspace_filter(workspace_id)

    client = get_qdrant_client()
    if not client.collection_exists(settings.QDRANT_COLLECTION):
        return []

    documents = []
    offset = None

    while True:

        points, next_offset = client.scroll(
            collection_name=settings.QDRANT_COLLECTION,
            scroll_filter=query_filter,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )

        for point in points:

            documents.append({
                **(point.payload or {}),
                "chunk_id": str(point.id)
            })

        if next_offset is None:
            break

        offset = next_offset

    return documents


def delete_document(
    workspace_id: str,
    document_id: str
) -> None:
    """Delete all chunks associated with a specific document."""

    client = get_qdrant_client()
    if not client.collection_exists(settings.QDRANT_COLLECTION):
        return

    query_filter = workspace_filter(workspace_id)

    query_filter.must.append(
        models.FieldCondition(
            key="document_id",
            match=models.MatchValue(
                value=document_id
            )
        )
    )

    client.delete(
        collection_name=settings.QDRANT_COLLECTION,
        points_selector=models.FilterSelector(
            filter=query_filter
        ),
        wait=True
    )


def delete_workspace_vectors(
    workspace_id: str
) -> None:
    """Delete all vector records belonging to a workspace."""

    client = get_qdrant_client()
    if not client.collection_exists(settings.QDRANT_COLLECTION):
        return

    client.delete(
        collection_name=settings.QDRANT_COLLECTION,
        points_selector=models.FilterSelector(
            filter=workspace_filter(workspace_id)
        ),
        wait=True
    )
