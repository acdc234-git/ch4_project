"""RAGAS 평가·회귀 검증 DTO."""
from typing import Literal

from pydantic import BaseModel, Field

PipelineMode = Literal["vector_only", "hybrid_rerank"]
QueryType = Literal["exact_keyword", "single_hop", "multi_hop"]

METRIC_NAMES = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")


class EvalQAItem(BaseModel):
    """Golden QA 한 문항. korean_products.json 에 실제로 있는 상품만 타겟으로 한다."""
    question_id: str
    query_type: QueryType
    question: str
    ground_truth: str = Field(description="모범 정답. Context Recall 의 분모가 된다")
    target_model_codes: list[str] = Field(default_factory=list)


class DatasetResponse(BaseModel):
    total: int
    by_query_type: dict[str, int]
    items: list[EvalQAItem]


class EvaluationRunRequest(BaseModel):
    mode: PipelineMode = "vector_only"
    top_k: int = Field(default=5, ge=1, le=10)
    limit: int | None = Field(default=None, ge=1, description="앞에서 N건만 평가. 비용 절약용")


class SampleEvaluationResult(BaseModel):
    question_id: str
    query_type: str
    question: str
    answer: str
    retrieved_count: int
    retrieved_model_codes: list[str] = Field(default_factory=list)
    context_precision: float | None = None
    context_recall: float | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None


class FailureDiagnosis(BaseModel):
    failure_type: str
    metric: str
    value: float
    threshold: float
    prescription: str


class EvaluationRunResponse(BaseModel):
    mode: PipelineMode
    samples_evaluated: int
    metrics: dict[str, float]
    diagnoses: list[FailureDiagnosis]
    per_sample: list[SampleEvaluationResult]
    compat_patch_applied: bool


class RegressionRequest(BaseModel):
    baseline_mode: PipelineMode = "vector_only"
    improved_mode: PipelineMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=10)
    limit: int | None = Field(default=None, ge=1)
    required_delta: float = Field(default=0.0, description="평균이 이 값 이상 올라야 통과")


class RegressionResponse(BaseModel):
    baseline: EvaluationRunResponse
    improved: EvaluationRunResponse
    improvement_delta: dict[str, float]
    mean_delta: float
    regression_passed: bool
    summary: str
