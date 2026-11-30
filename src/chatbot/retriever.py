"""부서 Pre-filtering + 유사도 임계치 검색."""
from langchain_core.documents import Document

from shared.core.config import settings
from shared.core.logger import get_logger
from shared.core.vector_store import get_vector_store
from shared.core.exceptions import VectorStoreException

logger = get_logger(__name__)


def search_policies(
    question: str,
    department: str | None = None,
    top_k: int = 4,
    score_threshold: float = 0.35,
) -> list[tuple[Document, float]]:
    """부서로 후보를 좁힌 뒤 임계치 이상만 돌려준다.

    임베딩은 '인사팀 문서인지 보안팀 문서인지' 같은 범주 구분에 약하다.
    department 를 JSONB 메타데이터로 분리해 두면 검색 전에 정확히 제한할 수 있다.
    """
    store = get_vector_store(settings.CHATBOT_COLLECTION)
    pg_filter = {"department": {"$eq": department}} if department else None
    try:
        scored = store.similarity_search_with_relevance_scores(
            question, k=top_k, filter=pg_filter
        )
    except Exception as exc:
        raise VectorStoreException(f"규정 검색에 실패했습니다: {exc}") from exc

    kept = [(doc, score) for doc, score in scored if score >= score_threshold]
    logger.info("검색 %d건 중 임계치(%.2f) 통과 %d건", len(scored), score_threshold, len(kept))
    return kept
