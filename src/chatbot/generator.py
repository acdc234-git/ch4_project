"""with_structured_output 으로 인용 번호를 강제하는 답변 생성."""
from langchain_core.documents import Document

from chatbot.schemas import CitationSource, CitedAnswerOutput
from shared.core.exceptions import ExternalServiceException
from shared.core.logger import get_logger
from shared.core.vector_store import get_llm

logger = get_logger(__name__)

NO_EVIDENCE_MESSAGE = "제공된 사내 규정 문서에서 해당 내용을 찾을 수 없습니다."

PROMPT = """당신은 사내 규정 안내 담당자입니다. 아래 <문맥>에 있는 내용만 근거로 답하십시오.

규칙
- 문맥에 없는 내용은 절대 지어내지 마십시오.
- 답변 문장 끝에 근거가 된 문맥 번호를 [1], [2] 형태로 표시하십시오.
- cited_numbers 에는 실제로 인용한 번호만 넣으십시오. 읽었지만 쓰지 않은 번호는 넣지 마십시오.
- 문맥만으로 답할 수 없으면 answer 를 정확히 다음 문장으로 쓰고 cited_numbers 는 비우십시오.
  "{no_evidence}"

<문맥>
{context}
</문맥>

질문: {question}
"""


def build_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] (부서: {d.metadata.get('department')} / 문서: {d.metadata.get('doc_id')} "
        f"/ {d.metadata.get('page')}쪽) {d.page_content}"
        for i, d in enumerate(docs, 1)
    )


def generate_cited_answer(question: str, docs: list[Document]) -> tuple[str, list[CitationSource]]:
    """답변과 '실제로 인용된' 출처만 돌려준다.

    검색된 문서를 전부 출처로 내보내면 쓰지도 않은 문서가 근거인 척한다.
    LLM 이 돌려준 cited_numbers 로 역매핑해 실제 인용분만 남긴다.
    """
    if not docs:
        return NO_EVIDENCE_MESSAGE, []

    llm = get_llm().with_structured_output(CitedAnswerOutput)
    try:
        result: CitedAnswerOutput = llm.invoke(
            PROMPT.format(context=build_context(docs), question=question,
                          no_evidence=NO_EVIDENCE_MESSAGE)
        )
    except Exception as exc:
        raise ExternalServiceException(f"답변 생성에 실패했습니다: {exc}") from exc

    if not result.cited_numbers:
        return NO_EVIDENCE_MESSAGE, []

    sources: list[CitationSource] = []
    for n in sorted(set(result.cited_numbers)):
        if not (1 <= n <= len(docs)):
            logger.warning("범위를 벗어난 인용 번호 %s 를 건너뜁니다.", n)
            continue
        d = docs[n - 1]
        sources.append(CitationSource(
            number=n,
            doc_id=d.metadata.get("doc_id", ""),
            department=d.metadata.get("department", ""),
            page=int(d.metadata.get("page", 1)),
            snippet=d.page_content[:150],
        ))
    return result.answer, sources
