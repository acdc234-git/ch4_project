"""표준 응답 스키마.

성공이든 실패든 **같은 봉투**로 나간다. 클라이언트가 분기 하나로 처리할 수 있고,
예외 처리기도 이 형식만 지키면 된다.
"""
from typing import Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ErrorDetail(BaseModel):
    code: str
    message: str
    field_errors: dict[str, str] | None = None


class APIResponse(BaseModel, Generic[T]):
    success: bool
    data: T | None = None
    error: ErrorDetail | None = None

    @classmethod
    def ok(cls, data: T) -> "APIResponse[T]":
        return cls(success=True, data=data)

    @classmethod
    def fail(
        cls,
        code: str,
        message: str,
        field_errors: dict[str, str] | None = None,
    ) -> "APIResponse[T]":
        return cls(
            success=False,
            error=ErrorDetail(code=code, message=message, field_errors=field_errors),
        )


class Pagination(BaseModel):
    total: int = Field(0, description="전체 건수")
    returned: int = Field(0, description="이번에 돌려준 건수")
