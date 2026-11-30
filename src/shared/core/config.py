"""환경 설정. 값을 코드에 박지 않고 .env 로 뺀다."""
import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-5-mini")
    REASONING_EFFORT: str = os.getenv("REASONING_EFFORT", "low")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5432/postgres",
    )

    # 도메인별 컬렉션 분리. 규정과 상품이 한 컬렉션에 섞이면 검색이 오염된다.
    CHATBOT_COLLECTION: str = os.getenv("CHATBOT_COLLECTION", "company_policies")
    RECOMMEND_COLLECTION: str = os.getenv("RECOMMEND_COLLECTION", "product_catalog")

    @property
    def PSYCOPG_DSN(self) -> str:
        """psycopg.connect() 는 'postgresql+psycopg://' 접두사를 모른다. 여기서 한 번만 변환한다."""
        return self.DATABASE_URL.replace("postgresql+psycopg://", "postgresql://")


settings = Settings()
