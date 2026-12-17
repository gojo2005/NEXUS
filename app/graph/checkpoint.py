"""
This file manages persistent LangGraph checkpoint storage for NEXUS.
It provides synchronous and asynchronous SQLite checkpointers
with controlled connection lifecycles and research thread IDs.
"""

from pathlib import Path

from contextlib import (
    contextmanager,
    asynccontextmanager
)

from collections.abc import (
    Iterator,
    AsyncIterator
)

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from langgraph.checkpoint.sqlite.aio import (
    AsyncSqliteSaver
)

from app.config import settings
from app.agents.models import (
    AgentResult, ResearchCitation, ResearchEvidence, ResearchPlan,
    ResearchTask, SynthesisResult
)

from app.utils.logger import get_logger


logger = get_logger(__name__)


def _serializer() -> JsonPlusSerializer:
    """Allow only the NEXUS models used in graph checkpoints."""
    return JsonPlusSerializer(allowed_msgpack_modules=[
        ResearchPlan, ResearchTask, ResearchEvidence, ResearchCitation,
        AgentResult, SynthesisResult
    ])


# ==========================================
# Checkpoint Database Path
# ==========================================

def get_checkpoint_path() -> Path:
    """Return the persistent checkpoint database path."""

    checkpoint_path = (
        settings.DATABASE_PATH.parent
        / "checkpoints.db"
    )

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    return checkpoint_path


# ==========================================
# Synchronous Checkpointer
# ==========================================

@contextmanager
def get_sync_checkpointer() -> Iterator[SqliteSaver]:
    """Create a synchronous persistent checkpointer."""

    checkpoint_path = get_checkpoint_path()

    logger.debug(
        "Opening synchronous checkpoint database"
    )

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        checkpointer.serde = _serializer()
        checkpointer.setup()

        yield checkpointer


# ==========================================
# Asynchronous Checkpointer
# ==========================================

@asynccontextmanager
async def get_async_checkpointer() -> AsyncIterator[
    AsyncSqliteSaver
]:
    """Create an asynchronous persistent checkpointer."""

    checkpoint_path = get_checkpoint_path()

    logger.debug(
        "Opening asynchronous checkpoint database"
    )

    async with AsyncSqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        checkpointer.serde = _serializer()
        await checkpointer.setup()

        yield checkpointer


# ==========================================
# Research Thread Configuration
# ==========================================

def create_thread_config(
    research_id: str,
    max_concurrency: int = 4,
    recursion_limit: int = 20
) -> dict:
    """Create LangGraph execution configuration."""

    if not research_id or not research_id.strip():

        raise ValueError(
            "Research ID is required for checkpointing."
        )

    return {
        "configurable": {
            "thread_id": research_id
        },
        "max_concurrency": max_concurrency,
        "recursion_limit": recursion_limit
    }
