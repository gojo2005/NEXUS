
"""
This file serves as the entry point of the NEXUS FastAPI backend.
It initializes application resources, registers API routers,
and manages communication between the frontend and backend.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import settings
from app.api.router import api_router
from app.storage.database import initialize_database


# ==========================================
# Application Lifecycle
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown operations."""

    # Create required storage directories
    settings.create_directories()

    # Initialize SQLite database tables
    initialize_database()

    print("NEXUS database initialized successfully.")
    print("NEXUS backend started successfully.")

    try:
        yield

    finally:
        print("NEXUS backend shutting down.")


# ==========================================
# FastAPI Application
# ==========================================

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Multi-Agent Multimodal Deep Research Platform",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)


# Register all modular API endpoints
app.include_router(api_router)


# ==========================================
# Root Endpoint
# ==========================================

@app.get("/", tags=["General"])
def root():
    """Return basic application information."""

    return {
        "application": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "description": "Agentic Multimodal Deep Research Platform",
        "status": "running"
    }
