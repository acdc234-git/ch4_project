from fastapi import APIRouter

from recommend.catalog_loader import sync_korean_products
from recommend.hybrid_rrf import hybrid_search
from recommend.query_rewriter import rewrite_query
from recommend.reranker import rerank_candidates
from recommend.schemas import (
    CatalogSyncRequest, CatalogSyncResponse, HybridHit, HybridSearchRequest,
    HybridSearchResponse, PersonalizedRecommendRequest, PersonalizedRecommendResponse,
    RecommendedProduct,
)
from shared.core.schemas import APIResponse

router = APIRouter(prefix="/v1/recommend", tags=["recommend"])


@router.post("/catalog/sync", response_model=APIResponse[CatalogSyncResponse])
async def catalog_sync(req: CatalogSyncRequest) -> APIResponse[CatalogSyncResponse]:
    return APIResponse.ok(CatalogSyncResponse(**sync_korean_products(req.file_path, req.batch_size)))


@router.post("/search/hybrid", response_model=APIResponse[HybridSearchResponse])
async def search_hybrid(req: HybridSearchRequest) -> APIResponse[HybridSearchResponse]:
    # 단일 질의 검색에서는 같은 문장을 두 검색기에 그대로 넣는다.
    # 이원화는 /personalized 에서 활동 로그를 근거로 수행한다.
    fused, pool = hybrid_search(
        keyword_query=req.query, semantic_query=req.query,
        category=req.category, max_budget=req.max_budget,
        bm25_weight=req.bm25_weight, vector_weight=req.vector_weight,
        rrf_k=req.rrf_k, top_k=req.top_k,
    )
    results = [
        HybridHit(
            rank=i, product_id=d.metadata.get("product_id", ""),
            model_code=d.metadata.get("model_code", ""), title=d.metadata.get("title", ""),
            price=int(d.metadata.get("price", 0)), rrf_score=round(score, 6),
            bm25_rank=br, vector_rank=vr,
        )
        for i, (d, score, br, vr) in enumerate(fused, 1)
    ]
    return APIResponse.ok(HybridSearchResponse(
        query=req.query,
        applied_filters={"category": req.category, "max_budget": req.max_budget,
                         "bm25_weight": req.bm25_weight, "vector_weight": req.vector_weight,
                         "rrf_k": req.rrf_k},
        candidate_pool=pool, results=results,
    ))


@router.post("/personalized", response_model=APIResponse[PersonalizedRecommendResponse])
async def personalized(req: PersonalizedRecommendRequest) -> APIResponse[PersonalizedRecommendResponse]:
    log = req.activity_log
    rewritten = rewrite_query(req.user_request, log)

    fused, pool = hybrid_search(
        keyword_query=rewritten.keyword_query, semantic_query=rewritten.semantic_query,
        category=log.preferred_category, max_budget=log.max_budget,
        top_k=10, candidate_k=20,
    )
    docs = [d for d, *_ in fused]
    reranked = rerank_candidates(docs, req.user_request, rewritten.intent_summary, log, req.top_k)

    recs = []
    for rank, item in enumerate(reranked.selected_items, 1):
        d = docs[item.doc_index - 1]
        recs.append(RecommendedProduct(
            rank=rank, product_id=d.metadata.get("product_id", ""),
            model_code=d.metadata.get("model_code", ""), title=d.metadata.get("title", ""),
            price=int(d.metadata.get("price", 0)),
            relevance_score=item.relevance_score,
            compressed_spec=item.compressed_spec, recommend_reason=item.recommend_reason,
        ))
    return APIResponse.ok(PersonalizedRecommendResponse(
        rewritten_query=rewritten, candidate_pool=pool, recommendations=recs,
    ))
