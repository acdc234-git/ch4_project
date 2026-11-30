"""활동 로그 기반 이원화 Query Rewrite."""
from recommend.schemas import RewrittenQueryOutput, UserActivityLog
from shared.core.exceptions import ExternalServiceException
from shared.core.logger import get_logger
from shared.core.vector_store import get_llm

logger = get_logger(__name__)

PROMPT = """고객의 쇼핑 활동 로그와 현재 요청을 보고 검색 질의를 **두 가지로 나누어** 만드십시오.

- keyword_query: BM25 어휘 검색용. 모델코드·브랜드·스펙 토큰을 공백으로 구분해 나열합니다.
  문장으로 쓰지 마십시오. 활동 로그에 모델코드가 있으면 반드시 포함하십시오.
- semantic_query: 벡터 의미 검색용. 사용 목적과 상황이 드러나는 서술형 한 문장으로 씁니다.
  모델코드를 나열하지 마십시오.
- intent_summary: 활동 로그와 현재 요청을 통합한 구매 의도 1줄 요약.

두 질의가 비슷하면 하이브리드를 쓰는 의미가 없습니다. 서로 다른 검색기를 위한 것입니다.

현재 요청: {user_request}

활동 로그
- 최근 검색어: {recent_searches}
- 클릭한 상품: {clicked_products}
- 관심 카테고리: {preferred_category}
- 최대 예산: {max_budget}
"""


def rewrite_query(user_request: str, activity_log: UserActivityLog) -> RewrittenQueryOutput:
    llm = get_llm().with_structured_output(RewrittenQueryOutput)
    try:
        return llm.invoke(PROMPT.format(
            user_request=user_request,
            recent_searches=", ".join(activity_log.recent_searches) or "없음",
            clicked_products=", ".join(activity_log.clicked_products) or "없음",
            preferred_category=activity_log.preferred_category or "제한 없음",
            max_budget=f"{activity_log.max_budget:,}원" if activity_log.max_budget else "제한 없음",
        ))
    except Exception as exc:
        raise ExternalServiceException(f"질의 변환에 실패했습니다: {exc}") from exc
