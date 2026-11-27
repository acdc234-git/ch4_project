"""환경 설정 한 곳.

값을 코드에 박지 않고 .env 로 뺀다. 그래야 제공자나 모델을 바꿀 때
호출부를 건드리지 않는다 (심화: 다형성 아키텍처).
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""

    llm_model: str = "gpt-5-mini"
    llm_reasoning_effort: str = "low"
    embedding_model: str = "text-embedding-3-small"

    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/rag"

    policy_collection: str = "company_policies"
    product_collection: str = "korean_products"

    # 청킹 비교 실험 기본값
    small_chunk_size: int = 300
    large_chunk_size: int = 1000
    chunk_overlap: int = 100

    # 검색 기본값
    score_threshold: float = 0.3
    top_k: int = 5
    candidate_k: int = 20
    rrf_k: int = 60
    w_bm25: float = 1.0
    w_vector: float = 1.0

    @property
    def psycopg_dsn(self) -> str:
        """langchain 용 URL 을 psycopg 가 직접 쓰는 DSN 으로 바꾼다.

        langchain-postgres 는 'postgresql+psycopg://' 를 쓰지만
        psycopg.connect() 는 그 접두사를 모른다. 여기서 한 번만 변환한다.
        """
        return self.database_url.replace("postgresql+psycopg://", "postgresql://")


@lru_cache
def get_settings() -> Settings:
    return Settings()
