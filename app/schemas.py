from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: UUID
    filename: str
    page_count: int
    created_at: datetime

    model_config = {"from_attributes": True}


class SourceOut(BaseModel):
    source: str
    document_id: UUID
    filename: str
    page_number: int
    excerpt: str
    score: float


class SearchOut(BaseModel):
    query: str
    results: list[SourceOut]


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=10)


class ChatOut(BaseModel):
    answer: str
    citations: list[SourceOut]

