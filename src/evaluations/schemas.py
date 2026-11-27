"""평가·회귀 검증 DTO."""
from typing import Literal

from pydantic import BaseModel, Field

PipelineMode = Literal["vector_only", "hybrid_rerank"]


class GoldenQAItem(BaseModel):
    question_id: str
    query_type: Literal["exact_keyword", "single_hop", "multi_hop"]
    question: str
    ground_truth: str
    reference_product_ids: list[str] = Field(default_factory=list)


class DatasetResponse(BaseModel):
    total: int
    by_query_type: dict[str, int]
    items: list[GoldenQAItem]


class RunRequest(BaseModel):
    mode: PipelineMode = "vector_only"
    top_k: int = Field(5, ge=1, le=20)
    limit: int | None = Field(None, ge=1, description="앞에서 N건만. 비용 절약용")


class SampleScore(BaseModel):
    question_id: str
    query_type: str
    question: str
    answer: str
    retrieved_count: int
    context_precision: float | None = None
    context_recall: float | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None


class Diagnosis(BaseModel):
    failure_type: str
    metric: str
    value: float
    threshold: float
    prescription: str


class RunResponse(BaseModel):
    mode: PipelineMode
    samples_evaluated: int
    metrics: dict[str, float]
    diagnoses: list[Diagnosis]
    per_sample: list[SampleScore]
    patch_applied: bool


class RegressionRequest(BaseModel):
    baseline_mode: PipelineMode = "vector_only"
    improved_mode: PipelineMode = "hybrid_rerank"
    top_k: int = Field(5, ge=1, le=20)
    limit: int | None = Field(None, ge=1)
    required_delta: float = Field(0.0, description="이 값 이상 올라야 통과로 본다")


class RegressionResponse(BaseModel):
    baseline: RunResponse
    improved: RunResponse
    improvement_delta: dict[str, float]
    mean_delta: float
    regression_passed: bool
    summary: str
