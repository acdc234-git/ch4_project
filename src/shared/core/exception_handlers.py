"""3단계 전역 예외 처리기.

1) SharedException        비즈니스 예외 -> 도메인이 정한 상태코드
2) RequestValidationError 입력 검증 실패 -> 422, 필드별 메시지로 정제
3) Exception              미처리 예외 -> 500, 내부 정보는 감추고 로그에만

어떤 경로로 실패하든 APIResponse.fail 봉투로 나가야 한다.
"""
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from shared.core.exceptions import SharedException
from shared.core.logger import get_logger
from shared.core.schemas import APIResponse

logger = get_logger(__name__)


def _json(status_code: int, body: APIResponse) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"))


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(SharedException)
    async def business_exception_handler(request: Request, exc: SharedException) -> JSONResponse:
        logger.warning("[%s] %s - %s", exc.error_code, request.url.path, exc.message)
        return _json(exc.status_code, APIResponse.fail(exc.error_code, exc.message, exc.errors))

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        # loc 은 ('body', 'activity_log', 'max_budget') 같은 튜플이다.
        # body/query 접두사는 떼고 사람이 읽을 경로로 만든다.
        field_errors: dict[str, str] = {}
        for err in exc.errors():
            parts = [str(p) for p in err.get("loc", ()) if p not in ("body", "query", "path")]
            field_errors[".".join(parts) or "(요청 본문)"] = err.get("msg", "")
        logger.warning("[VALIDATION_ERROR] %s - %s", request.url.path, field_errors)
        return _json(422, APIResponse.fail("VALIDATION_ERROR", "입력값 검증에 실패했습니다.", field_errors))

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        # 내부 메시지를 그대로 내보내지 않는다. 스택은 로그에만 남긴다.
        logger.exception("[INTERNAL_SERVER_ERROR] %s", request.url.path)
        return _json(500, APIResponse.fail("INTERNAL_SERVER_ERROR", "서버 내부 오류가 발생했습니다."))
