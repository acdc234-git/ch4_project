"""규정 챗봇 로직.

증분 적재와 인용 역매핑 두 가지가 핵심이다.
"""
import hashlib
import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from shared.core.config import get_settings
from shared.core.exceptions import InvalidInputError, VectorStoreError
from shared.core.logger import get_logger
from shared.core.vector_store import get_llm, get_raw_db_connection, get_vector_store
from src.chatbot.schemas import (
    AskRequest, AskResponse, ChunkPreviewRequest, ChunkPreviewResponse,
    Citation, CitedAnswerOutput, IndexRequest, IndexResponse, StrategyPreview,
)

log = get_logger(__name__)
DATA = Path(__file__).resolve().parents[2] / "data" / "company_policies.json"

NO_EVIDENCE_MESSAGE = "제공된 사내 규정 문서에서 해당 내용을 찾을 수 없습니다."

# 계층적 구분자. 문단 -> 줄 -> 문장 -> 어절 순으로 쪼갠다.
# 문장 중간에서 끊기면 그 청크만으로는 뜻이 안 통해 검색 품질이 떨어진다.
SEPARATORS = ["\n\n", "\n", ". ", "다. ", " ", ""]


def _splitter(size: int, overlap: int) -> RecursiveCharacterTextSplitter:
    if overlap >= size:
        raise InvalidInputError("chunk_overlap 은 chunk_size 보다 작아야 합니다.")
    return RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, separators=SEPARATORS,
        length_function=len, keep_separator=True,
    )


def _load_policies() -> list[dict[str, Any]]:
    if not DATA.exists():
        raise InvalidInputError(f"{DATA.name} 이 없습니다. scripts/generate_data.py 를 먼저 실행하세요.")
    return json.loads(DATA.read_text(encoding="utf-8"))


def _content_hash(text: str) -> str:
    """내용이 같으면 같은 해시. 이게 증분 적재의 기준이다."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _chunk_documents(size: int, overlap: int) -> list[Document]:
    sp = _splitter(size, overlap)
    docs: list[Document] = []
    for row in _load_policies():
        for i, piece in enumerate(sp.split_text(row["content"])):
            h = _content_hash(piece)
            docs.append(Document(
                page_content=piece,
                metadata={
                    "doc_id": row["doc_id"], "title": row["title"],
                    "department": row["department"], "chunk_index": i, "content_hash": h,
                },
            ))
    return docs


def preview_chunks(req: ChunkPreviewRequest) -> ChunkPreviewResponse:
    rows = _load_policies()

    def build(size: int) -> StrategyPreview:
        sp = _splitter(size, req.chunk_overlap)
        pieces = [p for r in rows for p in sp.split_text(r["content"])]
        lens = [len(p) for p in pieces] or [0]
        return StrategyPreview(
            chunk_size=size, chunk_overlap=req.chunk_overlap,
            total_chunks=len(pieces),
            avg_chars=round(sum(lens) / len(lens), 1), max_chars=max(lens),
            samples=pieces[: req.sample_count],
        )

    small, large = build(req.small_chunk_size), build(req.large_chunk_size)
    return ChunkPreviewResponse(
        source_documents=len(rows), small=small, large=large,
        comment=(
            f"작게 자르면 청크 {small.total_chunks}개(평균 {small.avg_chars}자)로 검색 정밀도가 오르지만 "
            f"문맥이 짧아 답변 근거가 부족해질 수 있다. 크게 자르면 {large.total_chunks}개"
            f"(평균 {large.avg_chars}자)로 문맥은 넉넉하나 관련 없는 내용이 함께 딸려온다."
        ),
    )


def _fetch_existing_hashes(collection: str) -> set[str]:
    """이미 적재된 청크의 해시를 모아온다.

    이게 없으면 재적재 때마다 전부 임베딩을 다시 호출한다. 돈과 시간이 그대로 나간다.
    컬렉션이 아직 없으면 빈 집합이다 (첫 적재).
    """
    sql = """
        SELECT e.cmetadata ->> 'content_hash'
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE c.name = %s AND e.cmetadata ? 'content_hash'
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


def index_documents(req: IndexRequest) -> IndexResponse:
    s = get_settings()
    docs = _chunk_documents(req.chunk_size, req.chunk_overlap)
    existing = _fetch_existing_hashes(s.policy_collection)

    fresh, ids = [], []
    for d in docs:
        h = d.metadata["content_hash"]
        if h in existing:
            continue
        # 커스텀 ID. 같은 청크가 두 번 들어가면 Top-K 가 중복으로 채워져
        # 검색 결과가 왜곡된다. ID 를 내용에 묶어 그걸 막는다.
        ids.append(f"{d.metadata['doc_id']}_{d.metadata['chunk_index']}_{h[:8]}")
        fresh.append(d)

    if fresh:
        store = get_vector_store(s.policy_collection)
        store.add_documents(fresh, ids=ids)

    skipped = len(docs) - len(fresh)
    return IndexResponse(
        total_chunks=len(docs), indexed_chunks=len(fresh), skipped_chunks=skipped,
        collection=s.policy_collection,
        message=(f"{len(fresh)}개를 새로 적재하고 {skipped}개는 해시가 같아 건너뛰었습니다."
                 if skipped else f"{len(fresh)}개를 적재했습니다."),
    )


_PROMPT = """당신은 사내 규정 안내 담당자입니다. 아래 <문맥>에 있는 내용만 근거로 답하세요.

규칙
- 문맥에 없는 내용은 절대 지어내지 마십시오.
- 답변 문장 안에 근거가 된 문맥의 번호를 [1], [2] 형태로 표시하십시오.
- cited_numbers 에는 실제로 인용한 번호만 넣으십시오. 읽었지만 쓰지 않은 번호는 넣지 마십시오.
- 문맥만으로 답할 수 없으면 has_answer 를 false 로 두고 answer 는 비워 두십시오.

<문맥>
{context}
</문맥>

질문: {question}
"""


def ask(req: AskRequest) -> AskResponse:
    s = get_settings()
    store = get_vector_store(s.policy_collection)

    # 부서 Pre-filtering. JSONB 필터라 DB 에서 걸러지고,
    # 임계치 미만 문서는 애초에 문맥에 넣지 않는다.
    flt = {"department": {"$eq": req.department}} if req.department else None
    try:
        hits = store.similarity_search_with_relevance_scores(
            req.question, k=req.top_k, filter=flt
        )
    except Exception as exc:
        raise VectorStoreError(f"검색에 실패했습니다: {exc}") from exc

    docs = [d for d, score in hits if score >= req.score_threshold]
    if not docs:
        return AskResponse(question=req.question, answer=NO_EVIDENCE_MESSAGE,
                           citations=[], retrieved_count=0,
                           department_filter=req.department)

    context = "\n\n".join(
        f"[{i}] ({d.metadata.get('department')} / {d.metadata.get('title')}) {d.page_content}"
        for i, d in enumerate(docs, 1)
    )
    llm = get_llm().with_structured_output(CitedAnswerOutput)
    out: CitedAnswerOutput = llm.invoke(_PROMPT.format(context=context, question=req.question))

    if not out.has_answer or not out.cited_numbers:
        return AskResponse(question=req.question, answer=NO_EVIDENCE_MESSAGE,
                           citations=[], retrieved_count=len(docs),
                           department_filter=req.department)

    # 역매핑: LLM 이 실제로 인용한 번호에 해당하는 문서만 출처로 돌려준다.
    cites = []
    for n in sorted(set(out.cited_numbers)):
        if 1 <= n <= len(docs):
            d = docs[n - 1]
            cites.append(Citation(
                number=n, doc_id=d.metadata.get("doc_id", ""),
                title=d.metadata.get("title", ""),
                department=d.metadata.get("department", ""),
                snippet=d.page_content[:120],
            ))
    return AskResponse(question=req.question, answer=out.answer, citations=cites,
                       retrieved_count=len(docs), department_filter=req.department)
