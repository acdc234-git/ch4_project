"""하이브리드 추천 로직.

적재는 배치 증분, 검색은 BM25 + 벡터를 가중 RRF 로 합치고, 개인화는
활동 로그 -> 이원화 질의 -> 1차 검색 -> Re-ranking 순으로 간다.
"""
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from shared.core.config import get_settings
from shared.core.exceptions import InvalidInputError, VectorStoreError
from shared.core.logger import get_logger
from shared.core.vector_store import get_llm, get_raw_db_connection, get_vector_store
from src.recommend.rrf import rrf
from src.recommend.schemas import (
    HybridSearchRequest, HybridSearchResponse, PersonalizedRequest,
    PersonalizedResponse, Recommendation, RerankOutput, RewrittenQueryOutput,
    ScoredProduct, SyncResponse,
)
from src.recommend.tokenizer import tokenize

log = get_logger(__name__)
DATA = Path(__file__).resolve().parents[2] / "data" / "korean_products.json"
BATCH_SIZE = 100
Mode = Literal["vector_only", "hybrid", "hybrid_rerank"]


def one_line_spec(p: dict[str, Any]) -> str:
    """불필요한 설명을 쳐낸 한 줄 하드웨어 요약."""
    return (f"{p['cpu']} / {p['gpu']} / RAM {p['ram_gb']}GB / "
            f"SSD {p['storage_gb']}GB / {p['weight_kg']}kg")


@lru_cache
def load_catalog() -> list[dict[str, Any]]:
    if not DATA.exists():
        raise InvalidInputError(f"{DATA.name} 이 없습니다. scripts/generate_data.py 를 먼저 실행하세요.")
    return json.loads(DATA.read_text(encoding="utf-8"))


def _page_content(p: dict[str, Any]) -> str:
    """임베딩·BM25 가 함께 보는 본문.

    모델코드를 본문 맨 앞에 둔다. 코드로 검색하는 사용자가 가장 많고,
    BM25 토크나이저가 여기서 코드 토큰을 뽑아 간다.
    """
    return (f"{p['model_code']} {p['name']} | {p['brand']} {p['category']} | "
            f"{one_line_spec(p)} | 가격 {p['price']:,}원 | "
            f"평점 {p['rating']} ({p['review_count']}건) | "
            f"리뷰 요약: {', '.join(p['reviews'])}")


def _metadata(p: dict[str, Any]) -> dict[str, Any]:
    return {k: p[k] for k in ("product_id", "model_code", "base_model", "brand",
                              "category", "price", "cpu", "gpu", "ram_gb",
                              "storage_gb", "weight_kg", "rating")}


@lru_cache
def _bm25() -> tuple[BM25Okapi, list[str]]:
    """카탈로그 전체로 BM25 색인을 만든다. 프로세스 수명 동안 한 번만."""
    rows = load_catalog()
    corpus = [tokenize(_page_content(p)) for p in rows]
    return BM25Okapi(corpus), [p["product_id"] for p in rows]


@lru_cache
def _by_id() -> dict[str, dict[str, Any]]:
    return {p["product_id"]: p for p in load_catalog()}


def _fetch_existing_product_ids(collection: str) -> set[str]:
    sql = """
        SELECT e.cmetadata ->> 'product_id'
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE c.name = %s AND e.cmetadata ? 'product_id'
    """
    try:
        conn = get_raw_db_connection()
    except Exception as exc:
        raise VectorStoreError(f"DB 연결에 실패했습니다: {exc}") from exc
    try:
        with conn.cursor() as cur:
            cur.execute(sql, (collection,))
            return {r[0] for r in cur.fetchall() if r[0]}
    except Exception:
        log.info("컬렉션 %s 가 아직 없습니다. 첫 적재로 처리합니다.", collection)
        return set()
    finally:
        conn.close()


def sync_catalog() -> SyncResponse:
    """1,000건을 100건씩 나눠 증분 적재한다.

    한 번에 1,000건을 임베딩하면 타임아웃이 난다. 그리고 이미 들어간 ID 는
    건너뛰어야 두 번째 호출이 공짜로 끝난다.
    """
    s = get_settings()
    rows = load_catalog()
    existing = _fetch_existing_product_ids(s.product_collection)
    fresh = [p for p in rows if p["product_id"] not in existing]

    batches = 0
    if fresh:
        store = get_vector_store(s.product_collection)
        for i in range(0, len(fresh), BATCH_SIZE):
            chunk = fresh[i : i + BATCH_SIZE]
            store.add_documents(
                [Document(page_content=_page_content(p), metadata=_metadata(p)) for p in chunk],
                ids=[p["product_id"] for p in chunk],
            )
            batches += 1
            log.info("배치 %d: %d건 적재", batches, len(chunk))

    skipped = len(rows) - len(fresh)
    return SyncResponse(
        total_in_file=len(rows), indexed=len(fresh), skipped=skipped,
        batches=batches, batch_size=BATCH_SIZE, collection=s.product_collection,
        message=(f"{len(fresh)}건 적재, {skipped}건은 이미 있어 건너뜀."
                 if skipped else f"{len(fresh)}건을 {batches}개 배치로 적재했습니다."),
    )


def _pg_filter(category: str | None, max_price: int | None) -> dict[str, Any] | None:
    """JSONB Pre-filtering. 예산 밖 상품은 검색 전에 빼버린다.

    사후 필터링과 다르다. 사후로 하면 Top-K 가 예산 초과 상품으로 채워진 뒤
    걸러져서 결과가 비어 버린다.
    """
    conds: list[dict[str, Any]] = []
    if category:
        conds.append({"category": {"$eq": category}})
    if max_price is not None:
        conds.append({"price": {"$lte": max_price}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def _bm25_ranked(query: str, n: int, allowed: set[str] | None) -> list[str]:
    bm, ids = _bm25()
    scores = bm.get_scores(tokenize(query))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    out = []
    for i in order:
        pid = ids[i]
        if scores[i] <= 0:
            break
        if allowed is not None and pid not in allowed:
            continue
        out.append(pid)
        if len(out) >= n:
            break
    return out


def _vector_ranked(query: str, n: int, flt: dict[str, Any] | None) -> list[str]:
    s = get_settings()
    store = get_vector_store(s.product_collection)
    try:
        docs = store.similarity_search(query, k=n, filter=flt)
    except Exception as exc:
        raise VectorStoreError(f"벡터 검색에 실패했습니다: {exc}") from exc
    return [d.metadata.get("product_id") for d in docs if d.metadata.get("product_id")]


def _allowed_ids(category: str | None, max_price: int | None) -> set[str] | None:
    """BM25 쪽에도 같은 필터를 적용한다. 한쪽만 걸면 결합 결과가 오염된다."""
    if not category and max_price is None:
        return None
    return {
        p["product_id"] for p in load_catalog()
        if (not category or p["category"] == category)
        and (max_price is None or p["price"] <= max_price)
    }


def search(
    keyword_query: str,
    semantic_query: str,
    mode: Mode = "hybrid",
    category: str | None = None,
    max_price: int | None = None,
    top_k: int = 5,
    candidate_k: int = 20,
    w_bm25: float = 1.0,
    w_vector: float = 1.0,
) -> list[tuple[str, float, int | None, int | None]]:
    """(product_id, rrf점수, bm25순위, 벡터순위) 목록을 돌려준다."""
    s = get_settings()
    flt = _pg_filter(category, max_price)
    vec = _vector_ranked(semantic_query, candidate_k, flt)

    if mode == "vector_only":
        return [(pid, 1.0 / (i + 1), None, i + 1) for i, pid in enumerate(vec[:top_k])]

    bm = _bm25_ranked(keyword_query, candidate_k, _allowed_ids(category, max_price))
    fused = rrf([bm, vec], weights=[w_bm25, w_vector], k=s.rrf_k, top_n=top_k)
    bpos = {pid: i + 1 for i, pid in enumerate(bm)}
    vpos = {pid: i + 1 for i, pid in enumerate(vec)}
    return [(pid, score, bpos.get(pid), vpos.get(pid)) for pid, score in fused]


def search_hybrid(req: HybridSearchRequest) -> HybridSearchResponse:
    rows = _by_id()
    hits = search(req.query, req.query, "hybrid", req.category, req.max_price,
                  req.top_k, req.candidate_k, req.w_bm25, req.w_vector)
    results = []
    for rank, (pid, score, br, vr) in enumerate(hits, 1):
        p = rows.get(pid)
        if not p:
            continue
        results.append(ScoredProduct(
            rank=rank, product_id=pid, model_code=p["model_code"], name=p["name"],
            price=p["price"], one_line_spec=one_line_spec(p),
            rrf_score=round(score, 6), bm25_rank=br, vector_rank=vr,
        ))
    return HybridSearchResponse(
        query=req.query, mode="hybrid",
        applied_filters={"category": req.category, "max_price": req.max_price,
                         "w_bm25": req.w_bm25, "w_vector": req.w_vector},
        results=results,
    )


_REWRITE_PROMPT = """고객의 쇼핑 활동 로그를 보고 검색 질의를 **두 가지로 나누어** 만드십시오.

- keyword_query: 어휘 검색(BM25)용. 모델코드, 브랜드, 스펙 명사를 그대로 나열합니다. 문장으로 쓰지 마십시오.
- semantic_query: 벡터 검색용. 용도와 상황이 드러나는 자연스러운 한 문장으로 씁니다.

두 질의가 똑같으면 안 됩니다. 서로 다른 검색기를 위한 것입니다.

활동 로그
- 조회한 모델코드: {viewed}
- 검색한 키워드: {keywords}
- 구매 이력 카테고리: {categories}
- 예산: {budget}
- 요구사항: {requirement}
"""

_RERANK_PROMPT = """아래 후보 상품들을 고객 요구에 맞게 다시 순위를 매기십시오.

판단 기준
- 요구사항에 적힌 CPU/GPU/RAM/저장장치/무게 조건을 **하나씩 대조**하십시오.
- 같은 라인업의 파생 모델이 여러 개면 조건을 더 많이 만족하는 쪽을 위로 올리십시오.
- 예산이 있으면 초과 상품은 내리십시오.

출력
- one_line_spec: 하드웨어만 한 줄로 압축합니다. 홍보 문구를 넣지 마십시오.
- reason: 이 고객의 활동 이력(조회 모델, 검색어, 요구사항)과 **직접 연결해서** 적으십시오.

고객 요구: {requirement}
예산: {budget}
조회한 모델코드: {viewed}

후보 (0-based 번호)
{candidates}

상위 {top_k}개만 고르십시오."""


def personalized(req: PersonalizedRequest) -> PersonalizedResponse:
    log_ = req.activity_log
    llm = get_llm()

    rewritten: RewrittenQueryOutput = llm.with_structured_output(RewrittenQueryOutput).invoke(
        _REWRITE_PROMPT.format(
            viewed=", ".join(log_.viewed_model_codes) or "없음",
            keywords=", ".join(log_.search_keywords) or "없음",
            categories=", ".join(log_.purchased_categories) or "없음",
            budget=f"{log_.budget:,}원" if log_.budget else "제한 없음",
            requirement=log_.requirement or "없음",
        )
    )

    hits = search(rewritten.keyword_query, rewritten.semantic_query, "hybrid",
                  category=None, max_price=log_.budget,
                  top_k=req.candidate_k, candidate_k=req.candidate_k)
    rows = _by_id()
    cands = [rows[pid] for pid, *_ in hits if pid in rows]
    if not cands:
        return PersonalizedResponse(rewritten=rewritten, candidates_considered=0,
                                    recommendations=[])

    listing = "\n".join(
        f"{i}. {p['model_code']} | {p['name']} | {one_line_spec(p)} | {p['price']:,}원"
        for i, p in enumerate(cands)
    )
    reranked: RerankOutput = llm.with_structured_output(RerankOutput).invoke(
        _RERANK_PROMPT.format(
            requirement=log_.requirement or "없음",
            budget=f"{log_.budget:,}원" if log_.budget else "제한 없음",
            viewed=", ".join(log_.viewed_model_codes) or "없음",
            candidates=listing, top_k=req.top_k,
        )
    )

    recs = []
    for rank, item in enumerate(reranked.ranked[: req.top_k], 1):
        if not (0 <= item.candidate_index < len(cands)):
            log.warning("후보 범위를 벗어난 인덱스 %s 를 건너뜁니다.", item.candidate_index)
            continue
        p = cands[item.candidate_index]
        recs.append(Recommendation(
            rank=rank, product_id=p["product_id"], model_code=p["model_code"],
            name=p["name"], price=p["price"],
            one_line_spec=item.one_line_spec or one_line_spec(p),
            reason=item.reason,
        ))
    return PersonalizedResponse(rewritten=rewritten, candidates_considered=len(cands),
                                recommendations=recs)
