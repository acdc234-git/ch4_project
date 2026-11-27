"""FastAPI 엔트리포인트.

lifespan 에서 서버가 일할 수 있는 상태를 미리 만든다. 첫 요청이 들어온 뒤에
데이터가 없다는 걸 알게 되면 늦다.
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from shared.core.config import get_settings
from shared.core.handlers import register_exception_handlers
from shared.core.logger import get_logger, setup_logging
from shared.core.schemas import APIResponse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REQUIRED = ("korean_products.json", "company_policies.json", "golden_qa.json")

setup_logging()
log = get_logger("main")


def _ensure_sample_data() -> list[str]:
    """필수 샘플 파일이 없으면 생성 스크립트를 돌려 만든다."""
    missing = [f for f in REQUIRED if not (DATA / f).exists()]
    if not missing:
        return []
    log.info("샘플 데이터가 없습니다 %s. 생성합니다.", missing)
    import runpy
    runpy.run_path(str(ROOT / "scripts" / "generate_data.py"), run_name="__main__")
    return missing


def _ensure_collections() -> list[str]:
    """컬렉션을 미리 열어 둔다(없으면 생성된다). DB 가 죽어 있으면 여기서 드러난다."""
    from shared.core.vector_store import get_vector_store

    s = get_settings()
    ready = []
    for name in (s.policy_collection, s.product_collection):
        try:
            get_vector_store(name)
            ready.append(name)
        except Exception as exc:
            # 기동 자체는 막지 않는다. DB 없이도 /chunks/preview 같은 건 돌아간다.
            log.warning("컬렉션 %s 준비 실패: %s", name, exc)
    return ready


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    log.info("기동 시작 | LLM=%s(effort=%s) | 임베딩=%s",
             s.llm_model, s.llm_reasoning_effort, s.embedding_model)
    created = _ensure_sample_data()
    log.info("샘플 데이터 준비 완료%s", f" (생성: {created})" if created else " (이미 존재)")
    ready = _ensure_collections()
    log.info("컬렉션 준비 완료: %s", ready or "없음 (DB 연결 확인 필요)")
    log.info("기동 완료")
    yield
    log.info("종료합니다")


app = FastAPI(
    title="RAG 통합 시스템",
    description="공통 인프라 / 사내 규정 챗봇 / 하이브리드 추천 / RAGAS 평가",
    version="0.1.0",
    lifespan=lifespan,
)
register_exception_handlers(app)

from src.chatbot.router import router as chatbot_router      # noqa: E402
from src.evaluations.router import router as eval_router      # noqa: E402
from src.recommend.router import router as recommend_router   # noqa: E402

app.include_router(chatbot_router)
app.include_router(recommend_router)
app.include_router(eval_router)


@app.get("/health", response_model=APIResponse[dict])
async def health() -> APIResponse[dict]:
    s = get_settings()
    return APIResponse.ok({
        "status": "ok",
        "llm_model": s.llm_model,
        "embedding_model": s.embedding_model,
        "collections": [s.policy_collection, s.product_collection],
    })
