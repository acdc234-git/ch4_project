"""추천 시스템 DTO."""
from typing import Literal

from pydantic import BaseModel, Field


class KoreanProductMetadata(BaseModel):
    product_id: str
    model_code: str
    base_model: str
    brand: str
    category: str
    price: int
    cpu: str
    gpu: str
    ram_gb: int
    storage_gb: int
    weight_kg: float
    rating: float


class SyncResponse(BaseModel):
    total_in_file: int
    indexed: int
    skipped: int
    batches: int
    batch_size: int
    collection: str
    message: str


class HybridSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    category: str | None = Field(None, description="JSONB $eq Pre-filtering")
    max_price: int | None = Field(None, ge=0, description="JSONB $lte Pre-filtering")
    top_k: int = Field(5, ge=1, le=20)
    candidate_k: int = Field(20, ge=5, le=100)
    w_bm25: float = Field(1.0, ge=0.0, le=5.0)
    w_vector: float = Field(1.0, ge=0.0, le=5.0)


class ScoredProduct(BaseModel):
    rank: int
    product_id: str
    model_code: str
    name: str
    price: int
    one_line_spec: str
    rrf_score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None


class HybridSearchResponse(BaseModel):
    query: str
    mode: Literal["vector_only", "hybrid", "hybrid_rerank"]
    applied_filters: dict[str, object]
    results: list[ScoredProduct]


class UserActivityLog(BaseModel):
    viewed_model_codes: list[str] = Field(default_factory=list)
    search_keywords: list[str] = Field(default_factory=list)
    purchased_categories: list[str] = Field(default_factory=list)
    budget: int | None = None
    requirement: str = Field("", description="사용자가 말로 적은 요구사항")


class RewrittenQueryOutput(BaseModel):
    """질의를 둘로 쪼갠다. 한 문장으로 두 검색기를 동시에 만족시킬 수 없다."""
    keyword_query: str = Field(..., description="BM25 용. 모델코드·브랜드·스펙 명사 위주")
    semantic_query: str = Field(..., description="벡터 용. 용도와 맥락을 담은 자연어 문장")
    inferred_needs: list[str] = Field(default_factory=list, description="로그에서 읽어낸 요구")


class RerankedItem(BaseModel):
    candidate_index: int = Field(..., description="후보 목록에서의 0-based 위치")
    one_line_spec: str = Field(..., description="CPU/GPU/RAM/저장장치/무게를 한 줄로 압축")
    reason: str = Field(..., description="이 사용자의 활동 이력과 연결한 추천 사유")


class RerankOutput(BaseModel):
    ranked: list[RerankedItem]


class PersonalizedRequest(BaseModel):
    activity_log: UserActivityLog
    top_k: int = Field(3, ge=1, le=10)
    candidate_k: int = Field(20, ge=5, le=50)


class Recommendation(BaseModel):
    rank: int
    product_id: str
    model_code: str
    name: str
    price: int
    one_line_spec: str
    reason: str


class PersonalizedResponse(BaseModel):
    rewritten: RewrittenQueryOutput
    candidates_considered: int
    recommendations: list[Recommendation]
