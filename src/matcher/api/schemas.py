"""Strict Pydantic v2 request/response models for the match API."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_SKILLS = 100            # per list
MAX_SKILL_CHARS = 100
MAX_RESUME_BYTES = 50 * 1024  # 50 KB of UTF-8


class MatchRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",           # unknown fields -> 422
        strict=True,              # no silent type coercion ("1.5" is not a number)
        str_strip_whitespace=True,
        json_schema_extra={"example": {
            "candidate_resume": "BSCS grad skilled in Python, SQL, FastAPI, Git...",
            "candidate_years_exp": 1.5,
            "job_title": "Junior AI Engineer",
            "required_skills": ["python", "fastapi", "sql", "docker"],
            "preferred_skills": ["pytest", "redis"],
        }},
    )

    candidate_resume: str = Field(min_length=1, description="Resume text, at most 50 KB (UTF-8).")
    candidate_years_exp: float = Field(ge=0, le=60, description="Years of experience.")
    job_title: str = Field(min_length=1, max_length=200)
    required_skills: list[str] = Field(min_length=1, max_length=MAX_SKILLS)
    preferred_skills: list[str] = Field(default_factory=list, max_length=MAX_SKILLS)
    job_min_years: float | None = Field(default=None, ge=0, le=60, description="Optional job experience range.")
    job_max_years: float | None = Field(default=None, ge=0, le=60)

    @field_validator("candidate_resume")
    @classmethod
    def _resume_size(cls, v: str) -> str:
        if len(v.encode("utf-8")) > MAX_RESUME_BYTES:
            raise ValueError(f"candidate_resume exceeds {MAX_RESUME_BYTES} bytes")
        return v

    @field_validator("required_skills", "preferred_skills")
    @classmethod
    def _skills_clean(cls, items: list[str]) -> list[str]:
        for s in items:
            if not s.strip():
                raise ValueError("skills must not be blank")
            if len(s) > MAX_SKILL_CHARS:
                raise ValueError(f"a skill is longer than {MAX_SKILL_CHARS} characters")
        return items

    @model_validator(mode="after")
    def _year_range(self) -> "MatchRequest":
        lo, hi = self.job_min_years, self.job_max_years
        if lo is not None and hi is not None and lo > hi:
            raise ValueError("job_min_years must be <= job_max_years")
        return self


class MatchResponse(BaseModel):
    score: float = Field(ge=0, le=100)
    matched_required: list[str]
    missing_required: list[str]
    model_version: str
    latency_ms: float
    request_id: str
    # extra explainability
    related_required: list[str] = []
    matched_preferred: list[str] = []
    missing_preferred: list[str] = []
    score_breakdown: dict[str, dict[str, float]] = {}
    capped: bool = False


class HealthResponse(BaseModel):
    status: str
    model_version: str
