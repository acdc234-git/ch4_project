"""추상 인터페이스 기반 팩토리.

핵심 규칙: 반환 타입이 전부 추상 타입이다. 호출부 어디에도 ChatOpenAI 나
PGVector 같은 벤더 클래스가 나오지 않는다. 그래야 .env 만 바꿔서 교체할 수 있다.
"""
from typing import Any, Protocol, runtime_checkable

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore

from shared.core.config import settings


@runtime_checkable
class DBConnection(Protocol):
    """psycopg 커넥션이 만족하는 최소 계약.

    psycopg.Connection 을 그대로 노출하면 호출부가 드라이버에 묶인다.
    with 문으로 쓰므로 컨텍스트 매니저까지 계약에 넣는다.
    """

    def cursor(self, *args: Any, **kwargs: Any) -> Any: ...
    def commit(self) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Any: ...
    def __exit__(self, *args: Any) -> Any: ...


def get_llm() -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    kwargs: dict[str, Any] = {"model": settings.LLM_MODEL, "api_key": settings.API_KEY}
    # reasoning 계열 모델만 reasoning_effort 를 받는다. gpt-4o-mini 같은 모델에 보내면
    # TypeError 가 아니라 400 이 돌아와서 아래 폴백이 안 걸린다. 모델 이름으로 먼저 거른다.
    model = settings.LLM_MODEL.lower()
    is_reasoning = model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
    if settings.REASONING_EFFORT and is_reasoning:
        kwargs["reasoning_effort"] = settings.REASONING_EFFORT
    try:
        return ChatOpenAI(**kwargs)
    except TypeError:
        kwargs.pop("reasoning_effort", None)
        return ChatOpenAI(**kwargs)


def get_embeddings() -> Embeddings:
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=settings.EMBEDDING_MODEL, api_key=settings.API_KEY)


def get_vector_store(collection_name: str) -> VectorStore:
    """코사인 거리 + JSONB 메타데이터로 PGVector 를 연다.

    use_jsonb=True 가 중요하다. 메타데이터가 JSONB 로 저장돼야
    category $eq, price $lte 같은 Pre-filtering 이 DB 쪽에서 걸린다.
    """
    from langchain_postgres import PGVector

    return PGVector(
        embeddings=get_embeddings(),
        collection_name=collection_name,
        connection=settings.DATABASE_URL,
        distance_strategy="cosine",
        use_jsonb=True,
    )


def get_raw_db_connection() -> DBConnection:
    """해시·ID 조회처럼 벡터 검색이 아닌 질의에 쓰는 생 커넥션."""
    import psycopg

    return psycopg.connect(settings.PSYCOPG_DSN)
