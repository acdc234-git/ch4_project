"""비즈니스 예외 계열.

HTTPException 을 직접 쓰지 않는다. 도메인 코드가 FastAPI 를 모르게 하려는 것이다.
여기서는 상태코드와 오류코드만 들고 있고 응답 변환은 exception_handlers 가 한다.
"""
from typing import Generic, TypeVar

from fastapi import status

T = TypeVar("T")


class SharedException(Exception, Generic[T]):
    """모든 애플리케이션 예외의 공통 부모."""

    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        error_code: str = "BAD_REQUEST",
        errors: T | None = None,
    ) -> None:
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.errors: T | None = errors
        super().__init__(message)


class BadRequestException(SharedException[T]):
    def __init__(self, message: str, error_code: str = "BAD_REQUEST", errors: T | None = None) -> None:
        super().__init__(message, status.HTTP_400_BAD_REQUEST, error_code, errors)


class NotFoundException(SharedException[None]):
    def __init__(self, message: str = "리소스를 찾을 수 없습니다.", error_code: str = "NOT_FOUND") -> None:
        super().__init__(message, status.HTTP_404_NOT_FOUND, error_code, None)


class ExternalServiceException(SharedException[None]):
    """LLM·임베딩 등 외부 호출 실패. 우리 잘못이 아니므로 502 로 구분한다."""

    def __init__(self, message: str = "외부 서비스 호출에 실패했습니다.",
                 error_code: str = "EXTERNAL_SERVICE_ERROR") -> None:
        super().__init__(message, status.HTTP_502_BAD_GATEWAY, error_code, None)


class VectorStoreException(SharedException[None]):
    def __init__(self, message: str = "벡터 스토어에 접근할 수 없습니다.",
                 error_code: str = "VECTOR_STORE_ERROR") -> None:
        super().__init__(message, status.HTTP_503_SERVICE_UNAVAILABLE, error_code, None)
