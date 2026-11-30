"""1,000건 상품 카탈로그를 배치 단위로 증분 적재."""
import json
from pathlib import Path

from langchain_core.documents import Document

from recommend.schemas import KoreanProductMetadata
from shared.core.config import settings
from shared.core.exceptions import NotFoundException
from shared.core.logger import get_logger
from shared.core.vector_store import get_raw_db_connection, get_vector_store

logger = get_logger(__name__)


def _fetch_existing_product_ids() -> set[str]:
    query = """
        SELECT e.cmetadata ->> 'product_id'
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE c.name = %s
    """
    existing: set[str] = set()
    try:
        with get_raw_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (settings.RECOMMEND_COLLECTION,))
                existing = {row[0] for row in cur.fetchall() if row[0]}
    except Exception as exc:
        logger.debug("기존 상품 ID 조회 스킵 (첫 적재로 처리): %s", exc)
    return existing


def item_to_document(item: dict) -> Document:
    """상품 하나를 Document 로 바꾼다.

    정형 스펙과 서술형 설명, 구어체 리뷰를 한 본문에 묶는다. 그래야 BM25 는
    16ZD90SP-KR0193 이나 RTX4070 같은 토큰을 정확히 때리고, 벡터는
    '백팩에 넣고 다니기 편한' 같은 맥락을 동시에 잡는다.
    """
    page_content = (
        f"[상품코드: {item['product_id']} | 모델코드: {item['model_code']}] {item['title']}\n"
        f"브랜드: {item['brand']} | 카테고리: {item['category']} | 가격: {item['price']:,}원\n"
        f"상세스펙: {item['specs']}\n"
        f"상품설명: {item['description']}\n"
        f"구매자리뷰: {item['reviews']}"
    )
    meta = KoreanProductMetadata(
        product_id=item["product_id"],
        model_code=item["model_code"],
        title=item["title"],
        brand=item["brand"],
        category=item["category"],
        price=int(item["price"]),
    )
    return Document(page_content=page_content, metadata=meta.model_dump())


def sync_korean_products(
    file_path: str = "data/korean_products.json",
    batch_size: int = 100,
) -> dict:
    """1,000건을 100건씩 나눠 증분 적재한다.

    한 번에 전송하면 임베딩 API 의 요청당 토큰 한도나 타임아웃에 걸린다.
    배치로 끊으면 중간에 끊겨도 이미 적재된 분은 product_id 로 보존돼 이어서 할 수 있다.
    """
    path = Path(file_path)
    if not path.exists():
        raise NotFoundException(f"상품 데이터셋 파일을 찾을 수 없습니다: {file_path}")

    raw_items: list[dict] = json.loads(path.read_text(encoding="utf-8"))
    existing_ids = _fetch_existing_product_ids()

    new_docs = [item_to_document(it) for it in raw_items if it["product_id"] not in existing_ids]
    skipped_count = len(raw_items) - len(new_docs)

    batches = 0
    if new_docs:
        store = get_vector_store(settings.RECOMMEND_COLLECTION)
        for start in range(0, len(new_docs), batch_size):
            batch = new_docs[start : start + batch_size]
            store.add_documents(batch, ids=[d.metadata["product_id"] for d in batch])
            batches += 1
            logger.info("카탈로그 배치 적재: %d / %d건", start + len(batch), len(new_docs))

    return {
        "file_path": file_path,
        "total_in_json": len(raw_items),
        "newly_inserted_count": len(new_docs),
        "skipped_existing_count": skipped_count,
        "batch_size": batch_size,
        "batches": batches,
    }
