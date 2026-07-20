"""Error models shared across the API boundary."""

from typing import Literal

from pydantic import BaseModel

ErrorCode = Literal["upstream_error", "internal_error"]


class ErrorInfo(BaseModel):
    """Safe, user-presentable error description. Never carries user content."""

    code: ErrorCode
    message: str


class ErrorResponse(BaseModel):
    """JSON error body returned by non-streaming endpoints."""

    error: ErrorInfo
