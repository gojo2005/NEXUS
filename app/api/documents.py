"""
This file defines document management endpoints for NEXUS.
It handles PDF uploads, document listing and deletion, and
exposes the hybrid retrieval engine through FastAPI.
"""

import asyncio
import sqlite3

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    HTTPException,
    Response,
    status
)

from fastapi.responses import JSONResponse

from app.config import settings

from app.schemas import (
    DocumentResponse,
    DocumentUploadResponse,
    RetrievalRequest,
    RetrievalResponse
)

from app.services.document import DocumentService

from app.storage.workspace import WorkspaceRepository

from app.rag.hybrid_retriever import aretrieve_hybrid


router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)


# ==========================================
# PDF Upload
# ==========================================

@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED
)
async def upload_document(
    workspace_id: str = Form(...),
    file: UploadFile = File(...),
    enable_ocr: bool = Form(True),
    enable_vision: bool = Form(False)
):
    """Upload and index a PDF document."""

    maximum_size = (
        settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    )

    try:

        # Reuse Starlette's spooled upload instead of retaining a second PDF
        # in memory throughout parsing, OCR and embedding.
        if file.size is not None and file.size > maximum_size:

            raise HTTPException(
                status_code=413,
                detail="Uploaded file is too large."
            )

        service = DocumentService()

        result = await asyncio.to_thread(
            service.upload,
            content=file.file,
            filename=file.filename or "document.pdf",
            workspace_id=workspace_id,
            enable_ocr=enable_ocr,
            enable_vision=enable_vision
        )

        response = DocumentUploadResponse.model_validate(
            result
        )

        if response.duplicate:

            return JSONResponse(
                status_code=200,
                content=response.model_dump(
                    mode="json"
                )
            )

        if response.document.status == "failed":

            return JSONResponse(
                status_code=500,
                content=response.model_dump(
                    mode="json"
                )
            )

        return response

    except LookupError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        ) from error

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except sqlite3.IntegrityError as error:

        raise HTTPException(
            status_code=409,
            detail="Document or workspace conflict."
        ) from error

    finally:

        await file.close()


# ==========================================
# Hybrid Document Retrieval
# ==========================================

@router.post(
    "/retrieve",
    response_model=RetrievalResponse
)
async def retrieve_documents(
    request: RetrievalRequest
) -> RetrievalResponse:
    """Search indexed documents using Hybrid RAG."""

    workspace = await asyncio.to_thread(
        WorkspaceRepository().get_by_id,
        request.workspace_id
    )

    if workspace is None:

        raise HTTPException(
            status_code=404,
            detail="Workspace not found."
        )

    results = await aretrieve_hybrid(
        query=request.query,
        workspace_id=request.workspace_id,
        top_k=request.top_k,
        use_reranking=request.use_reranking,
        expand_parents=request.expand_parents
    )

    return RetrievalResponse(
        query=request.query,
        total_results=len(results),
        results=results
    )


# ==========================================
# List Workspace Documents
# ==========================================

@router.get(
    "/{workspace_id}",
    response_model=list[DocumentResponse]
)
def list_documents(
    workspace_id: str
) -> list[DocumentResponse]:
    """Retrieve documents belonging to a workspace."""

    service = DocumentService()

    try:

        return service.list_documents(
            workspace_id
        )

    except LookupError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        ) from error


# ==========================================
# Delete Document
# ==========================================

@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT
)
def remove_document(
    document_id: str
) -> Response:
    """Remove a document and its stored resources."""

    service = DocumentService()

    try:

        service.delete(document_id)

    except LookupError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        ) from error

    return Response(
        status_code=status.HTTP_204_NO_CONTENT
    )