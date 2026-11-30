"""BM25 와 벡터 검색을 가중 RRF 로 결합."""
from langchain_core.documents import Document

from recommend.bm25_retriever import search_bm25_catalog
from shared.core.config import settings
from shared.core.exceptions import VectorStoreException
from shared.core.logger import get_logger
from shared.core.vector_store import get_vector_store

logger = get_logger(__name__)


def build_pg_filter(category: str | None, max_budget: int | None) -> dict | None:
    """JSONB Pre-filtering 조건을 만든다.

    사후 필터링과 다르다. 사후로 하면 Top-K 가 예산 초과 상품으로 채워진 뒤
    걸러져서 결과가 비어 버린다. 검색 전에 후보 공간에서 빼야 한다.
    """
    conds: list[dict] = []
    if category:
        conds.append({"category": {"$eq": category}})
    if max_budget is not None:
        conds.append({"price": {"$lte": max_budget}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def search_vector_catalog(
    query: str, top_k: int = 8, category: str | None = None, max_budget: int | None = None
) -> list[Document]:
    store = get_vector_store(settings.RECOMMEND_COLLECTION)
    try:
        return store.similarity_search(query, k=top_k, filter=build_pg_filter(category, max_budget))
    except Exception as exc:
        raise VectorStoreException(f"상품 벡터 검색에 실패했습니다: {exc}") from exc


def hybrid_search(
    keyword_query: str,
    semantic_query: str,
    category: str | None = None,
    max_budget: int | None = None,
    bm25_weight: float = 0.6,
    vector_weight: float = 0.4,
    rrf_k: int = 60,
    top_k: int = 5,
    candidate_k: int = 20,
) -> tuple[list[tuple[Document, float, int | None, int | None]], int]:
    """가중 RRF 결합.

        score(d) = Σ  w_i / (k + rank_i(d))

    점수가 아니라 순위를 쓰는 이유: BM25 점수는 상한이 없고 코사인 유사도는 0~1 이라
    단순 합산하면 BM25 가 압도한다. RRF 는 정규화 가정 없이 합칠 수 있다.
    대신 순위만 쓰면 검색기의 품질 차이까지 버리므로 가중치로 되돌린다.
    """
    bm_hits = search_bm25_catalog(keyword_query, candidate_k, category, max_budget)
    vec_hits = search_vector_catalog(semantic_query, candidate_k, category, max_budget)

    by_id: dict[str, Document] = {}
    scores: dict[str, float] = {}
    bm_rank: dict[str, int] = {}
    vec_rank: dict[str, int] = {}

    for rank, (doc, _) in enumerate(bm_hits, 1):
        pid = doc.metadata.get("product_id")
        if not pid:
            continue
        by_id.setdefault(pid, doc)
        bm_rank[pid] = rank
        scores[pid] = scores.get(pid, 0.0) + bm25_weight / (rrf_k + rank)

    for rank, doc in enumerate(vec_hits, 1):
        pid = doc.metadata.get("product_id")
        if not pid:
            continue
        by_id.setdefault(pid, doc)
        vec_rank[pid] = rank
        scores[pid] = scores.get(pid, 0.0) + vector_weight / (rrf_k + rank)

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    fused = [(by_id[pid], score, bm_rank.get(pid), vec_rank.get(pid)) for pid, score in ordered]
    logger.info("RRF 결합: BM25 %d건 + 벡터 %d건 -> 후보 %d건, 상위 %d건 반환",
                len(bm_hits), len(vec_hits), len(by_id), len(fused))
    return fused, len(by_id)
