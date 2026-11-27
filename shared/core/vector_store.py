"""추상 인터페이스 기반 팩토리.

핵심 규칙: **반환 타입이 전부 추상 타입이다.**
ChatOpenAI 나 PGVector 같은 벤더 클래스를 돌려주지 않는다. 그래야 호출부가
벤더를 모르고, .env 만 바꿔서 제공자를 교체할 수 있다.
"""
from typing import Any, Protocol, runtime_checkable

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore

from shared.core.config import get_settings


@runtime_checkable
class DBConnection(Protocol):
    """psycopg 커넥션이 만족하는 최소 계약.

    psycopg.Connection 을 그대로 노출하면 호출부가 psycopg 에 묶인다.
    우리가 실제로 쓰는 것만 Protocol 로 적어 두면 드라이버를 바꿔도 된다.
    """

    def cursor(self, *args: Any, **kwargs: Any) -> Any: ...
    def commit(self) -> None: ...
    def close(self) -> None: ...


def get_llm() -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    s = get_settings()
    kwargs: dict[str, Any] = {
        "model": s.llm_model,
        "api_key": s.openai_api_key,
    }
    # reasoning 모델만 reasoning_effort 를 받는다. 아닌 모델에 넘기면 400 이 난다.
    if s.llm_reasoning_effort:
        kwargs["reasoning_effort"] = s.llm_reasoning_effort
    try:
        return ChatOpenAI(**kwargs)
    except TypeError:
        kwargs.pop("reasoning_effort", None)
        return ChatOpenAI(**kwargs)


def get_embeddings() -> Embeddings:
    from langchain_openai import OpenAIEmbeddings

    s = get_settings()
    return OpenAIEmbeddings(model=s.embedding_model, api_key=s.openai_api_key)


def get_vector_store(collection_name: str) -> VectorStore:
    """코사인 거리 + JSONB 메타데이터로 PGVector 를 연다.

    use_jsonb=True 가 중요하다. 메타데이터가 JSONB 로 저장돼야
    department $eq, price $lte 같은 Pre-filtering 이 DB 쪽에서 걸린다.
    """
    from langchain_postgres import PGVector

    s = get_settings()
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=collection_name,
        connection=s.database_url,
        distance_strategy="cosine",
        use_jsonb=True,
    )


def get_raw_db_connection() -> DBConnection:
    """해시 조회처럼 벡터 검색이 아닌 질의에 쓰는 생 커넥션."""
    import psycopg

    return psycopg.connect(get_settings().psycopg_dsn)
