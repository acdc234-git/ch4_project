from fastapi import APIRouter

from shared.core.schemas import APIResponse
from src.recommend import service
from src.recommend.schemas import (
    HybridSearchRequest, HybridSearchResponse, PersonalizedRequest,
    PersonalizedResponse, SyncResponse,
)

router = APIRouter(prefix="/v1/recommend", tags=["recommend"])


@router.post("/catalog/sync", response_model=APIResponse[SyncResponse])
async def sync() -> APIResponse[SyncResponse]:
    return APIResponse.ok(service.sync_catalog())


@router.post("/search/hybrid", response_model=APIResponse[HybridSearchResponse])
async def hybrid(req: HybridSearchRequest) -> APIResponse[HybridSearchResponse]:
    return APIResponse.ok(service.search_hybrid(req))


@router.post("/personalized", response_model=APIResponse[PersonalizedResponse])
async def personalized(req: PersonalizedRequest) -> APIResponse[PersonalizedResponse]:
    return APIResponse.ok(service.personalized(req))
