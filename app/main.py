
"""
This file serves as the entry point of the NEXUS FastAPI backend.
It initializes application resources, registers API routers,
and manages communication between the frontend and backend.
"""

from contextlib import asynccontextmanager
from secrets import compare_digest

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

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

    token = settings.NEXUS_API_TOKEN.get_secret_value()
    if settings.RENDER or settings.APP_ENV == "production" or token:
        if len(token) < 32 or not token.isascii() or not token.isprintable() or token.strip() != token:
            raise RuntimeError("Set NEXUS_API_TOKEN to a random ASCII secret of at least 32 characters.")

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


class RequireAccess:
    """Protect even multipart uploads before parsing. Pass SSE through unchanged."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] not in {"/", "/health"}:
            token = settings.NEXUS_API_TOKEN.get_secret_value()
            if token or settings.RENDER or settings.APP_ENV == "production":
                supplied = Headers(scope=scope).get("authorization", "")
                if not token or not compare_digest(supplied.encode(), f"Bearer {token}".encode()):
                    response = JSONResponse(
                        {"detail": "Access denied"}, status_code=401,
                        headers={"WWW-Authenticate": "Bearer"}
                    )
                    await response(scope, receive, send)
                    return
        await self.app(scope, receive, send)


app.add_middleware(RequireAccess)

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
