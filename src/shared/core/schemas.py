"""제네릭 표준 응답 스키마.

성공이든 실패든 같은 봉투로 나간다. 클라이언트가 분기 하나로 처리할 수 있고
예외 처리기도 이 형식만 지키면 된다.
"""
from typing import Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


class ErrorBody(BaseModel):
    code: str
    message: str
    errors: object | None = None


class APIResponse(BaseModel, Generic[T]):
    success: bool
    data: T | None = None
    error: ErrorBody | None = None

    @classmethod
    def ok(cls, data: T) -> "APIResponse[T]":
        return cls(success=True, data=data)

    @classmethod
    def fail(cls, code: str, message: str, errors: object | None = None) -> "APIResponse[T]":
        return cls(success=False, error=ErrorBody(code=code, message=message, errors=errors))
