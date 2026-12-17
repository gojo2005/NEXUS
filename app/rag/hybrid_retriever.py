"""
This file combines all retrieval strategies used by NEXUS.
It orchestrates dense retrieval, BM25, rank fusion, reranking
and parent-child expansion into a unified retrieval pipeline.
"""

import asyncio

from time import perf_counter

from app.config import settings

from app.rag.dense_retriever import retrieve_dense
from app.rag.sparse_retriever import retrieve_sparse
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.references import extract_requested_pages, figure_labels, prioritize_references
from app.rag.reranker import rerank_documents
from app.rag.parent_retriever import expand_parent_context

from app.utils.logger import get_logger


logger = get_logger(__name__)


def retrieve_hybrid(
    query: str,
    workspace_id: str,
    top_k: int | None = None,
    use_reranking: bool = True,
    expand_parents: bool = True
) -> list[dict]:
    """Execute the complete hybrid retrieval pipeline."""

    start_time = perf_counter()

    query = query.strip()

    if not query:
        raise ValueError(
            "Retrieval query cannot be empty."
        )

    if not workspace_id or not workspace_id.strip():
        raise ValueError(
            "Workspace ID is required."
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

    logger.info(
        "Starting hybrid retrieval"
    )

    # ======================================
    # Step 1: Dense semantic retrieval
    # ======================================

    dense_results = retrieve_dense(
        query=query,
        workspace_id=workspace_id,
        top_k=settings.DENSE_TOP_K
    )

    # ======================================
    # Step 2: Sparse keyword retrieval
    # ======================================

    sparse_results = retrieve_sparse(
        query=query,
        workspace_id=workspace_id,
        top_k=settings.SPARSE_TOP_K
    )

    # ======================================
    # Step 3: Reciprocal Rank Fusion
    # ======================================

    fused_results = reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results
    )

    if not fused_results:
        return []

    # ======================================
    # Step 4: Cross-encoder reranking
    # ======================================

    pages = extract_requested_pages(query)
    figures = figure_labels(query)
    if use_reranking:

        ranked_results = rerank_documents(
            query=query,
            documents=fused_results,
            top_k=len(fused_results) if pages or figures else limit
        )

    else:

        ranked_results = fused_results

    if pages or figures:
        ranked_results = prioritize_references(ranked_results, pages, figures)
    ranked_results = ranked_results[:limit]

    # ======================================
    # Step 5: Parent-child context expansion
    # ======================================

    if expand_parents:

        final_results = expand_parent_context(
            ranked_results
        )

    else:

        final_results = ranked_results

    elapsed_time = perf_counter() - start_time

    logger.info(
        "Hybrid retrieval completed in %.3f seconds "
        "with %s final contexts",
        elapsed_time,
        len(final_results)
    )

    return final_results


async def aretrieve_hybrid(
    query: str,
    workspace_id: str,
    top_k: int | None = None,
    use_reranking: bool = True,
    expand_parents: bool = True
) -> list[dict]:
    """Run hybrid retrieval without blocking the event loop."""

    return await asyncio.to_thread(
        retrieve_hybrid,
        query=query,
        workspace_id=workspace_id,
        top_k=top_k,
        use_reranking=use_reranking,
        expand_parents=expand_parents
    )