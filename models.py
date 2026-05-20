"""Pydantic models for the exam conversion system."""

from pydantic import BaseModel


class QAPair(BaseModel):
    question_id: str = ""
    question: str = ""
    options: str = ""
    answer: str = ""


class ConvertResult(BaseModel):
    success: bool
    file_id: str = ""
    total_questions: int = 0
    error: str = ""


class ProgressResponse(BaseModel):
    status: str  # "processing" | "done" | "cancelled" | "not_found"
    current: int = 0
    total: int = 0
    log: list[str] = []
    result: dict | None = None


class HealthResponse(BaseModel):
    status: str


class SessionSummary(BaseModel):
    id: str
    created_at: str
    status: str
    total_questions: int
    question_filename: str = ""
    answer_filename: str = ""
    upload_type: str = "separate"


class SessionDetail(BaseModel):
    session: SessionSummary
    qa_pairs: list[QAPair]


class SessionList(BaseModel):
    sessions: list[SessionSummary]
