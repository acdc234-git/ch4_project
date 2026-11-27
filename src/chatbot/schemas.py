"""사내 규정 챗봇 DTO."""
from pydantic import BaseModel, Field


class PolicyMetadata(BaseModel):
    """청크에 붙는 표준 메타데이터. 필터링과 출처 표기가 전부 여기서 나온다."""
    doc_id: str
    title: str
    department: str
    chunk_index: int
    content_hash: str


class ChunkPreviewRequest(BaseModel):
    small_chunk_size: int = Field(300, ge=50, le=4000)
    large_chunk_size: int = Field(1000, ge=50, le=4000)
    chunk_overlap: int = Field(100, ge=0, le=1000)
    sample_count: int = Field(2, ge=0, le=10, description="전략마다 보여줄 샘플 청크 수")


class StrategyPreview(BaseModel):
    chunk_size: int
    chunk_overlap: int
    total_chunks: int
    avg_chars: float
    max_chars: int
    samples: list[str]


class ChunkPreviewResponse(BaseModel):
    source_documents: int
    small: StrategyPreview
    large: StrategyPreview
    comment: str


class IndexRequest(BaseModel):
    chunk_size: int = Field(1000, ge=50, le=4000)
    chunk_overlap: int = Field(100, ge=0, le=1000)


class IndexResponse(BaseModel):
    total_chunks: int
    indexed_chunks: int
    skipped_chunks: int
    collection: str
    message: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2)
    department: str | None = Field(None, description="부서 Pre-filtering. 없으면 전체 검색")
    top_k: int = Field(5, ge=1, le=20)
    score_threshold: float = Field(0.3, ge=0.0, le=1.0)


class Citation(BaseModel):
    number: int
    doc_id: str
    title: str
    department: str
    snippet: str


class CitedAnswerOutput(BaseModel):
    """LLM 이 이 구조로 답하게 강제한다 (with_structured_output).

    cited_numbers 가 핵심이다. 검색된 문서를 전부 출처로 내보내면
    실제로 쓰지 않은 문서까지 근거인 척하게 된다.
    """
    answer: str = Field(..., description="문장 안에 [1], [2] 형태로 인용 번호를 단 답변")
    cited_numbers: list[int] = Field(default_factory=list, description="실제로 인용한 번호만")
    has_answer: bool = Field(..., description="제공된 문맥만으로 답할 수 있으면 True")


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    retrieved_count: int
    department_filter: str | None
