from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class IngestCreateRequest(BaseModel):
    manifest_path: str = Field(..., description="Path to JSON manifest with sample list.")
    max_attempts: int | None = Field(
        default=None, ge=1, le=10, description="Override default retry count."
    )


class QueryCreateRequest(BaseModel):
    query_text: str = Field(..., min_length=1)
    top_k: int = Field(default=10, ge=1, le=100)
    filters: dict[str, Any] = Field(default_factory=dict)
    max_attempts: int | None = Field(default=None, ge=1, le=10)


class OpenRecognitionCreateRequest(BaseModel):
    manifest_path: str = Field(..., description="Path to JSON manifest with sample list.")
    max_terms_per_image: int | None = Field(default=None, ge=1, le=50)
    max_attempts: int | None = Field(default=None, ge=1, le=10)


class DeleteCreateRequest(BaseModel):
    patch_id: str = Field(..., min_length=1)
    delete_orphan_concepts: bool = Field(default=True)
    max_attempts: int | None = Field(default=None, ge=1, le=10)


class PurgeAllRequest(BaseModel):
    delete_task_history: bool = Field(default=True)


class TaskAcceptedResponse(BaseModel):
    task_id: str
    status: str


class TaskStatusResponse(BaseModel):
    task_id: str
    task_type: str
    status: str
    attempts: int
    max_attempts: int
    error: str | None
    result: dict[str, Any] | None
    progress: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime
