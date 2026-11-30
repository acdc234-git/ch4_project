"""2단계 Re-ranking 과 맥락 압축."""
from langchain_core.documents import Document

from recommend.schemas import RerankOutput, UserActivityLog
from shared.core.exceptions import ExternalServiceException
from shared.core.logger import get_logger
from shared.core.vector_store import get_llm

logger = get_logger(__name__)

PROMPT = """후보 상품들을 고객의 구매 의도에 맞게 다시 순위를 매기십시오.

판단 기준
- 요청에 적힌 CPU·GPU·RAM·저장장치·무게 조건을 후보의 상세스펙과 **하나씩 대조**하십시오.
- 같은 라인업의 파생 모델이 여러 개면 조건을 더 많이 만족하는 쪽을 위로 올리십시오.
  (예: 16ZD90SP-KR0193 과 16ZD90SP-KR0361 은 설명이 비슷해도 스펙이 다릅니다)
- 예산이 있으면 초과 상품은 내리십시오.
- 고객이 이미 클릭한 상품과 같은 계열이면 가점을 주십시오.

출력
- doc_index: 아래 후보 번호 (1부터 시작)
- relevance_score: 구매 의도 적합도 0.0 ~ 1.0
- compressed_spec: 스펙과 설명에서 핵심만 뽑은 1문장. 홍보 문구를 넣지 마십시오.
- recommend_reason: 고객의 활동 로그·리뷰와 **직접 연결해서** 적으십시오.

구매 의도: {intent_summary}
현재 요청: {user_request}
클릭한 상품: {clicked_products}
최대 예산: {max_budget}

후보
{candidates}

상위 {top_k}개만 고르십시오."""


def rerank_candidates(
    docs: list[Document],
    user_request: str,
    intent_summary: str,
    activity_log: UserActivityLog,
    top_k: int = 3,
) -> RerankOutput:
    if not docs:
        return RerankOutput(selected_items=[])

    listing = "\n\n".join(f"{i}. {d.page_content}" for i, d in enumerate(docs, 1))
    llm = get_llm().with_structured_output(RerankOutput)
    try:
        result: RerankOutput = llm.invoke(PROMPT.format(
            intent_summary=intent_summary,
            user_request=user_request,
            clicked_products=", ".join(activity_log.clicked_products) or "없음",
            max_budget=f"{activity_log.max_budget:,}원" if activity_log.max_budget else "제한 없음",
            candidates=listing,
            top_k=top_k,
        ))
    except Exception as exc:
        raise ExternalServiceException(f"재정렬에 실패했습니다: {exc}") from exc

    # 범위를 벗어난 번호는 버린다. LLM 이 없는 후보를 지목하면 엉뚱한 상품이 추천된다.
    valid = [it for it in result.selected_items if 1 <= it.doc_index <= len(docs)]
    dropped = len(result.selected_items) - len(valid)
    if dropped:
        logger.warning("후보 범위를 벗어난 doc_index %d건을 버렸습니다.", dropped)
    return RerankOutput(selected_items=valid[:top_k])
