from fastapi import APIRouter

from shared.core.schemas import APIResponse
from src.evaluations import service
from src.evaluations.schemas import (
    DatasetResponse, RegressionRequest, RegressionResponse, RunRequest, RunResponse,
)

router = APIRouter(prefix="/v1/evaluations", tags=["evaluations"])


@router.get("/dataset", response_model=APIResponse[DatasetResponse])
async def dataset() -> APIResponse[DatasetResponse]:
    return APIResponse.ok(service.dataset())


@router.post("/run", response_model=APIResponse[RunResponse])
async def run(req: RunRequest) -> APIResponse[RunResponse]:
    return APIResponse.ok(service.run(req))


@router.post("/regression", response_model=APIResponse[RegressionResponse])
async def regression(req: RegressionRequest) -> APIResponse[RegressionResponse]:
    return APIResponse.ok(service.regression(req))
