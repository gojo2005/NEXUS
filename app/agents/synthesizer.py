"""
This file implements the Synthesizer Agent of NEXUS.
It aggregates evidence, manages context budgets and generates
citation-backed research answers with optional token streaming.
"""

import re
import json

from time import perf_counter
from typing import Literal

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from app.agents.models import (
    AgentResult,
    ResearchEvidence,
    ResearchCitation,
    SynthesisResult
)

from app.schemas import CONTEXT_LIMIT
from shared.markdown_math import segments
from app.services.llm import get_text_llm

from app.prompts.synthesis import SYNTHESIS_PROMPT

from app.streaming.token_stream import stream_llm_answer

from app.utils.logger import get_logger


logger = get_logger(__name__)


# ==========================================
# Context Budget Configuration
# ==========================================

QUICK_CONTEXT_BUDGET = 16000

DEEP_CONTEXT_BUDGET = 40000

MAX_EVIDENCE_CONTENT = 6000

MAX_QUICK_SOURCES = 10

MAX_DEEP_SOURCES = 24


# ==========================================
# Evidence Aggregation
# ==========================================

def aggregate_evidence(
    agent_results: list[AgentResult]
) -> list[ResearchEvidence]:
    """Combine and deduplicate worker evidence."""

    evidence = []

    seen_sources = set()

    for result in agent_results:

        for item in result.evidence:

            normalized_content = " ".join(
                item.content.lower().split()
            )

            if not normalized_content:
                continue

            if item.url:

                source_key = (
                    item.url.rstrip("/"),
                    normalized_content
                )

            elif item.document_id:

                source_key = (
                    item.document_id,
                    item.page,
                    normalized_content
                )

            else:

                source_key = (
                    item.title.lower(),
                    normalized_content
                )

            if source_key in seen_sources:
                continue

            seen_sources.add(source_key)

            evidence.append(item)

    return evidence


# ==========================================
# Context Budget Management
# ==========================================

def build_evidence_context(
    evidence: list[ResearchEvidence],
    mode: Literal["quick", "deep"]
) -> tuple[str, dict[str, ResearchEvidence]]:
    """Prepare bounded context and citation mappings."""

    context_budget = (
        QUICK_CONTEXT_BUDGET
        if mode == "quick"
        else DEEP_CONTEXT_BUDGET
    )

    max_sources = (
        MAX_QUICK_SOURCES
        if mode == "quick"
        else MAX_DEEP_SOURCES
    )

    context_blocks = []

    citation_map = {}

    used_characters = 0

    # Balance evidence across different source types.

    groups = {}

    for item in evidence:

        groups.setdefault(
            item.source_type, []
        ).append(item)

    balanced_evidence = []

    while any(groups.values()):

        for group in groups.values():

            if group:

                balanced_evidence.append(
                    group.pop(0)
                )

    # Assign citation identifiers and build context.

    for item in balanced_evidence:

        if len(citation_map) >= max_sources:
            break

        citation_id = (
            f"S{len(citation_map) + 1}"
        )

        source_data = {
            "citation_id": citation_id,
            "source_type": item.source_type,
            "title": item.title[:500],
            "url": item.url,
            "filename": item.filename,
            "page": item.page,
            "content": item.content[
                :MAX_EVIDENCE_CONTENT
            ]
        }

        if item.source_type == "arxiv":
            source_data.update(
                authors=(item.metadata.get("authors") or [])[:10],
                published=item.metadata.get("published"),
                evidence_scope=item.metadata.get("evidence_scope"),
                peer_review_verified=item.metadata.get("peer_review_verified", False),
            )

        block = json.dumps(
            source_data,
            ensure_ascii=False
        )

        remaining_budget = (
            context_budget - used_characters
        )

        if len(block) + 2 > remaining_budget:
            continue

        context_blocks.append(block)

        citation_map[citation_id] = item

        used_characters += len(block) + 2

    return (
        "\n\n".join(context_blocks),
        citation_map
    )


# ==========================================
# Citation Extraction
# ==========================================

_CITATION = re.compile(r"\[(S[0-9]+)\]|【(S[0-9]+)】")


def _citation_markers(answer: str):
    """Recognize both observed Groq formats in prose, never in code or math."""
    offset = 0
    for kind, value in segments(answer, raw_math=True):
        if kind == "text":
            for marker in _CITATION.finditer(value):
                yield offset + marker.start(), offset + marker.end(), marker[1] or marker[2]
        offset += len(value)


def _format_citations(answer: str, citation_map: dict[str, ResearchEvidence]) -> str:
    parts = []
    start = 0
    for left, right, identifier in _citation_markers(answer):
        parts.append(answer[start:left])
        parts.append(f"[{identifier}]" if identifier in citation_map else "[unverified citation]")
        start = right
    return "".join([*parts, answer[start:]])


def extract_citations(
    answer: str,
    citation_map: dict[str, ResearchEvidence]
) -> tuple[list[ResearchCitation], list[str]]:
    """Resolve citation identifiers against real evidence."""

    referenced_ids = (identifier for _, _, identifier in _citation_markers(answer))

    citations = []

    invalid_ids = []

    seen_ids = set()

    for citation_id in referenced_ids:

        if citation_id in seen_ids:
            continue

        seen_ids.add(citation_id)

        item = citation_map.get(citation_id)

        if item is None:

            invalid_ids.append(citation_id)

            continue

        citations.append(

            ResearchCitation(
                citation_id=citation_id,
                evidence_id=item.evidence_id,
                source_type=item.source_type,
                title=item.title,
                url=item.url,
                document_id=item.document_id,
                filename=item.filename,
                page=item.page,
                metadata=item.metadata
            )
        )

    return citations, invalid_ids


# ==========================================
# Research Limitations
# ==========================================

def collect_limitations(
    agent_results: list[AgentResult]
) -> list[str]:
    """Collect failures and limitations from workers."""

    limitations = []

    for result in agent_results:

        if result.status != "completed":

            limitations.append(
                f"{result.agent} agent returned "
                f"{result.status} results."
            )

        for error in result.errors:

            limitations.append(
                f"{result.agent}: {error}"
            )

    return list(dict.fromkeys(limitations))


# ==========================================
# Main Synthesizer Agent
# ==========================================

def synthesize_research(
    query: str,
    agent_results: list[AgentResult],
    mode: Literal["quick", "deep"] = "quick",
    research_id: str | None = None,
    enable_streaming: bool = False
) -> SynthesisResult:
    """Generate an evidence-grounded answer with optional provisional chunks."""

    start_time = perf_counter()

    logger.info(
        "Synthesizer Agent started | Streaming: %s",
        enable_streaming
    )

    evidence = aggregate_evidence(
        agent_results
    )

    limitations = collect_limitations(
        agent_results
    )

    # Step 1: Handle unavailable evidence.

    if not evidence:

        return SynthesisResult(
            answer=(
                "Insufficient research evidence was "
                "available to answer this question reliably."
            ),
            limitations=limitations,
            status="failed",
            execution_time_seconds=round(
                perf_counter() - start_time, 3
            )
        )

    # Step 2: Prepare bounded research context.

    context, citation_map = build_evidence_context(
        evidence,
        mode
    )

    if not citation_map:

        return SynthesisResult(
            answer=(
                "No collected evidence could be included "
                "within the research context budget."
            ),
            limitations=limitations,
            total_evidence=len(evidence),
            status="failed",
            execution_time_seconds=round(
                perf_counter() - start_time, 3
            )
        )

    if len(citation_map) < len(evidence):

        limitations.append(CONTEXT_LIMIT)

    try:

        # Step 3: Initialize the synthesis LLM.

        model = get_text_llm()

        messages = [

            SystemMessage(
                content=SYNTHESIS_PROMPT
            ),

            HumanMessage(
                content=f"""
Research question:
{query}

Research mode:
{mode}

Known research limitations:
{json.dumps(limitations)}

Collected research evidence:
{context}

Generate the final research answer using only
supported evidence and valid citation identifiers.
"""
            )
        ]

        # Step 4: Generate the final answer.

        if enable_streaming:

            if not research_id:

                raise ValueError(
                    "Research ID is required for streaming."
                )

            # Generate and emit incremental answer chunks.

            answer = stream_llm_answer(
                llm=model,
                messages=messages,
                research_id=research_id
            )

        else:

            # Standard non-streaming research execution.

            response = model.invoke(messages)

            answer = response.content

        if (
            not isinstance(answer, str)
            or not answer.strip()
        ):

            raise ValueError(
                "Invalid synthesis response."
            )

        # Step 5: Resolve generated citations.

        citations, invalid_ids = extract_citations(
            answer,
            citation_map
        )

        if invalid_ids:

            limitations.append(
                "The generated answer contained "
                "unverified citation identifiers."
            )

        answer = _format_citations(answer, citation_map)

        if not citations:

            limitations.append(
                "The generated answer contains "
                "no validated source citations."
            )

        # Step 6: Determine synthesis status.

        status = (
            "partial"
            if limitations
            else "completed"
        )

        elapsed_time = perf_counter() - start_time

        logger.info(
            "Synthesis completed with %s citations "
            "in %.3f seconds",
            len(citations),
            elapsed_time
        )

        return SynthesisResult(
            answer=answer,
            citations=citations,
            limitations=limitations,
            total_evidence=len(evidence),
            evidence_used=len(citation_map),
            status=status,
            execution_time_seconds=round(
                elapsed_time, 3
            )
        )

    except Exception as error:

        logger.warning(
            "Research synthesis failed: %s",
            type(error).__name__
        )

        limitations.append(
            f"Synthesis failed: "
            f"{type(error).__name__}"
        )

        # Preserve collected evidence if the LLM fails.

        fallback_lines = []

        for citation_id, item in citation_map.items():

            fallback_lines.append(
                f"**{item.title}** [{citation_id}]\n\n"
                f"{item.content[:500]}"
            )

        fallback_answer = (
            "Research evidence was collected, but "
            "LLM synthesis was unavailable.\n\n"
            + "\n\n".join(fallback_lines)
        )

        citations, _ = extract_citations(
            fallback_answer,
            citation_map
        )

        return SynthesisResult(
            answer=fallback_answer,
            citations=citations,
            limitations=limitations,
            total_evidence=len(evidence),
            evidence_used=len(citation_map),
            status="partial",
            execution_time_seconds=round(
                perf_counter() - start_time, 3
            )
        )
