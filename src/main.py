"""FastAPI 엔트리포인트.

실행: uvicorn main:app --app-dir src --reload   (프로젝트 루트에서)
data/ 경로를 상대경로로 읽으므로 cwd 는 프로젝트 루트여야 한다.
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from shared.core.config import settings
from shared.core.exception_handlers import register_exception_handlers
from shared.core.logger import get_logger, setup_logging
from shared.core.schemas import APIResponse

setup_logging()
logger = get_logger("main")

REQUIRED_FILES = ("data/hr_policy.txt", "data/security_guide.txt", "data/korean_products.json")


def _check_sample_files() -> list[str]:
    missing = [f for f in REQUIRED_FILES if not Path(f).exists()]
    if missing:
        logger.warning("필수 데이터 파일이 없습니다: %s (cwd=%s)", missing, Path.cwd())
    return missing


def _prepare_collections() -> list[str]:
    """컬렉션을 미리 연다(없으면 생성된다). DB 가 죽어 있으면 여기서 드러난다."""
    from shared.core.vector_store import get_vector_store

    ready: list[str] = []
    for name in (settings.CHATBOT_COLLECTION, settings.RECOMMEND_COLLECTION):
        try:
            get_vector_store(name)
            ready.append(name)
        except Exception as exc:
            # 기동 자체는 막지 않는다. DB 없이도 /chunks/preview 는 동작한다.
            logger.warning("컬렉션 %s 준비 실패: %s", name, exc)
    return ready


def _prepare_golden_qa() -> int:
    from evaluation.dataset_builder import load_golden_qa

    try:
        return len(load_golden_qa())
    except Exception as exc:
        logger.warning("Golden QA 준비 실패: %s", exc)
        return 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("기동 시작 | LLM=%s(effort=%s) | 임베딩=%s",
                settings.LLM_MODEL, settings.REASONING_EFFORT, settings.EMBEDDING_MODEL)
    missing = _check_sample_files()
    logger.info("샘플 데이터 확인 완료%s", f" — 누락: {missing}" if missing else " (모두 존재)")
    ready = _prepare_collections()
    logger.info("컬렉션 준비: %s", ready or "없음 (DATABASE_URL 확인 필요)")
    logger.info("Golden QA %d건 준비", _prepare_golden_qa())
    logger.info("기동 완료")
    yield
    logger.info("종료합니다")


app = FastAPI(
    title="RAG 통합 시스템",
    description="공통 인프라 / 사내 규정 챗봇 / 하이브리드 상품 추천 / RAGAS 정량 평가",
    version="0.1.0",
    lifespan=lifespan,
)
register_exception_handlers(app)

from chatbot.router import router as chatbot_router        # noqa: E402
from evaluation.router import router as evaluation_router   # noqa: E402
from recommend.router import router as recommend_router     # noqa: E402

app.include_router(chatbot_router)
app.include_router(recommend_router)
app.include_router(evaluation_router)


@app.get("/health", response_model=APIResponse[dict])
async def health() -> APIResponse[dict]:
    return APIResponse.ok({
        "status": "ok",
        "llm_model": settings.LLM_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL,
        "collections": [settings.CHATBOT_COLLECTION, settings.RECOMMEND_COLLECTION],
    })
