"""비즈니스 예외 계열.

HTTPException 을 직접 쓰지 않는 이유: 도메인 코드가 FastAPI 를 모르게 하려는 것이다.
여기서 code/status 만 들고 있고, 응답 형식 변환은 handlers.py 가 한다.
"""


class SharedException(Exception):
    code = "INTERNAL_ERROR"
    status_code = 500
    message = "처리 중 오류가 발생했습니다."

    def __init__(self, message: str | None = None, **ctx: object) -> None:
        self.message = message or self.message
        self.ctx = ctx
        super().__init__(self.message)


class NotFoundError(SharedException):
    code = "NOT_FOUND"
    status_code = 404
    message = "대상을 찾을 수 없습니다."


class InvalidInputError(SharedException):
    code = "INVALID_INPUT"
    status_code = 400
    message = "입력값이 올바르지 않습니다."


class ExternalServiceError(SharedException):
    code = "EXTERNAL_SERVICE_ERROR"
    status_code = 502
    message = "외부 서비스 호출에 실패했습니다."


class VectorStoreError(SharedException):
    code = "VECTOR_STORE_ERROR"
    status_code = 503
    message = "벡터 스토어에 접근할 수 없습니다."
