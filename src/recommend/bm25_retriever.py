"""모델코드·스펙 토큰 매칭에 강한 BM25 검색기."""
import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from shared.core.config import settings
from shared.core.logger import get_logger
from shared.core.vector_store import get_raw_db_connection

logger = get_logger(__name__)


def tokenize_korean_catalog(text: str) -> list[str]:
    """한글 어절, 영문 브랜드, 하이픈 모델코드를 보존해 토큰화한다.

    16zd90sp-kr0193 을 통째로만 두면 '16ZD90SP' 로 검색할 때 안 걸리고,
    조각으로만 두면 전체 코드를 정확히 친 사용자가 손해를 본다. 둘 다 넣는다.
    질의와 문서에 같은 함수를 써야 한다. 한쪽만 쪼개면 여전히 안 맞는다.
    """
    cleaned = re.sub(r"[^\w\s\-/]", " ", text.lower())
    tokens: list[str] = []
    for raw in cleaned.split():
        if len(raw) <= 1:
            continue
        tokens.append(raw)
        if "-" in raw:
            tokens.extend(p for p in raw.split("-") if len(p) > 1)
        if "/" in raw:
            tokens.extend(p for p in raw.split("/") if len(p) > 1)
    return tokens


def fetch_filtered_catalog_docs(
    category: str | None = None,
    max_budget: int | None = None,
) -> list[Document]:
    """PGVector 에서 카테고리·예산 조건을 만족하는 상품 문서를 로드한다."""
    query = """
        SELECT e.document, e.cmetadata
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE c.name = %s
    """
    docs: list[Document] = []
    with get_raw_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (settings.RECOMMEND_COLLECTION,))
            for content, meta in cur.fetchall():
                metadata = meta or {}
                if category and metadata.get("category") != category:
                    continue
                if max_budget is not None and metadata.get("price", 0) > max_budget:
                    continue
                docs.append(Document(page_content=content, metadata=metadata))
    logger.info("BM25 대상 코퍼스 %d건 (category=%s, max_budget=%s)", len(docs), category, max_budget)
    return docs


def search_bm25_catalog(
    query: str,
    top_k: int = 8,
    category: str | None = None,
    max_budget: int | None = None,
) -> list[tuple[Document, float]]:
    docs = fetch_filtered_catalog_docs(category=category, max_budget=max_budget)
    if not docs:
        return []

    bm25 = BM25Okapi([tokenize_korean_catalog(d.page_content) for d in docs])
    scores = bm25.get_scores(tokenize_korean_catalog(query))
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [(d, float(s)) for d, s in ranked[:top_k]]
