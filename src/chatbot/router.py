from fastapi import APIRouter

from shared.core.schemas import APIResponse
from src.chatbot import service
from src.chatbot.schemas import (
    AskRequest, AskResponse, ChunkPreviewRequest, ChunkPreviewResponse,
    IndexRequest, IndexResponse,
)

router = APIRouter(prefix="/v1/chatbot", tags=["chatbot"])


@router.post("/chunks/preview", response_model=APIResponse[ChunkPreviewResponse])
async def preview(req: ChunkPreviewRequest) -> APIResponse[ChunkPreviewResponse]:
    return APIResponse.ok(service.preview_chunks(req))


@router.post("/documents/index", response_model=APIResponse[IndexResponse])
async def index(req: IndexRequest) -> APIResponse[IndexResponse]:
    return APIResponse.ok(service.index_documents(req))


@router.post("/ask", response_model=APIResponse[AskResponse])
async def ask(req: AskRequest) -> APIResponse[AskResponse]:
    return APIResponse.ok(service.ask(req))
