from fastapi import APIRouter

from evaluation.regression_service import get_dataset, run_evaluation, run_regression
from evaluation.schemas import (
    DatasetResponse, EvaluationRunRequest, EvaluationRunResponse,
    RegressionRequest, RegressionResponse,
)
from shared.core.schemas import APIResponse

router = APIRouter(prefix="/v1/evaluations", tags=["evaluations"])


@router.get("/dataset", response_model=APIResponse[DatasetResponse])
async def dataset() -> APIResponse[DatasetResponse]:
    return APIResponse.ok(get_dataset())


@router.post("/run", response_model=APIResponse[EvaluationRunResponse])
async def run(req: EvaluationRunRequest) -> APIResponse[EvaluationRunResponse]:
    return APIResponse.ok(run_evaluation(req))


@router.post("/regression", response_model=APIResponse[RegressionResponse])
async def regression(req: RegressionRequest) -> APIResponse[RegressionResponse]:
    return APIResponse.ok(run_regression(req))
