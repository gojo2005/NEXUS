"""
This file implements BM25-based sparse retrieval for NEXUS.
It ranks document chunks using keyword relevance and term
statistics, complementing semantic dense vector retrieval.
"""

import re

import numpy as np

from rank_bm25 import BM25Okapi

from app.config import settings
from app.rag.vector_store import get_workspace_documents
from app.utils.logger import get_logger


logger = get_logger(__name__)


def tokenize(text: str) -> list[str]:
    """Convert text into normalized lexical tokens."""

    return re.findall(
        r"\b[\w]+\b",
        text.lower()
    )


def retrieve_sparse(
    query: str,
    workspace_id: str,
    top_k: int | None = None
) -> list[dict]:
    """Retrieve relevant document chunks using BM25."""

    limit = (
        settings.SPARSE_TOP_K
        if top_k is None
        else top_k
    )

    if limit < 1:
        raise ValueError("top_k must be positive.")

    # Convert the query into lexical tokens
    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    # Retrieve chunks belonging to this workspace
    documents = get_workspace_documents(
        workspace_id
    )

    if not documents:
        return []

    # Tokenize documents and remove empty token sequences
    valid_documents = []
    tokenized_corpus = []

    for document in documents:

        tokens = tokenize(
            document.get("text", "")
        )

        if tokens:
            valid_documents.append(document)
            tokenized_corpus.append(tokens)

    if not tokenized_corpus:
        return []

    # Initialize the BM25 ranking algorithm
    bm25 = BM25Okapi(
        tokenized_corpus,
        k1=1.5,
        b=0.75
    )

    # Calculate relevance scores for every document
    scores = bm25.get_scores(query_tokens)

    # Sort document indices by descending BM25 score
    ranked_indices = np.argsort(
        -scores,
        kind="stable"
    )

    results = []
    query_terms = set(query_tokens)

    for index in ranked_indices:

        # Exclude documents without lexical matches.
        # BM25 scores can be zero or negative in small corpora,
        # so we do not rely only on a positive-score threshold.
        if not query_terms.intersection(
            tokenized_corpus[index]
        ):
            continue

        document = valid_documents[index]

        results.append({
            **document,
            "sparse_score": float(scores[index]),
            "sparse_rank": len(results) + 1
        })

        if len(results) >= limit:
            break

    logger.info(
        "Sparse retrieval returned %s chunks",
        len(results)
    )

    return results