from fastapi import APIRouter

from chatbot.chunker import preview_chunking
from chatbot.generator import generate_cited_answer
from chatbot.indexer import index_policy_document
from chatbot.retriever import search_policies
from chatbot.schemas import (
    ChatbotAskRequest, ChatbotAskResponse, ChunkPreviewRequest, ChunkPreviewResponse,
    IndexDocumentRequest, IndexDocumentResponse,
)
from shared.core.schemas import APIResponse

router = APIRouter(prefix="/v1/chatbot", tags=["chatbot"])


@router.post("/chunks/preview", response_model=APIResponse[ChunkPreviewResponse])
async def chunks_preview(req: ChunkPreviewRequest) -> APIResponse[ChunkPreviewResponse]:
    result = preview_chunking(req.file_path, req.small_chunk_size,
                              req.large_chunk_size, req.chunk_overlap)
    small, large = result["small_strategy"], result["large_strategy"]
    comment = (
        f"{small['chunk_size']}자로 자르면 {small['count']}청크(평균 {small['avg_chars']}자)로 "
        f"검색 정밀도는 오르지만 문맥이 끊겨 답변 근거가 부족해질 수 있다. "
        f"{large['chunk_size']}자로 자르면 {large['count']}청크(평균 {large['avg_chars']}자)로 "
        f"문맥은 넉넉하나 여러 조항이 섞여 임베딩의 초점이 흐려진다. "
        f"규정 문서에서는 400~600자가 균형점이다."
    )
    return APIResponse.ok(ChunkPreviewResponse(file_path=req.file_path, comment=comment, **result))


@router.post("/documents/index", response_model=APIResponse[IndexDocumentResponse])
async def documents_index(req: IndexDocumentRequest) -> APIResponse[IndexDocumentResponse]:
    result = index_policy_document(req.file_path, req.doc_id, req.department,
                                   req.chunk_size, req.chunk_overlap)
    return APIResponse.ok(IndexDocumentResponse(**result))


@router.post("/ask", response_model=APIResponse[ChatbotAskResponse])
async def ask(req: ChatbotAskRequest) -> APIResponse[ChatbotAskResponse]:
    hits = search_policies(req.question, req.department, req.top_k, req.score_threshold)
    docs = [doc for doc, _ in hits]
    answer, sources = generate_cited_answer(req.question, docs)
    return APIResponse.ok(ChatbotAskResponse(
        question=req.question, answer=answer, sources=sources,
        retrieved_count=len(docs), department_filter=req.department,
    ))
