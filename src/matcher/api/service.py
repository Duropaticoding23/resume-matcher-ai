"""Framework-free match service: built once at startup, reused per request."""
from __future__ import annotations

from pathlib import Path

from matcher.ranking.hybrid_matcher import HybridMatcher, candidate_text, job_text
from matcher.taxonomy.normalizer import extract_skills

GOLDEN_DIR = Path(__file__).resolve().parents[3] / "data" / "eval" / "golden_v1"


def _corpus() -> list[str]:
    """Unlabelled texts used only to learn TF-IDF vocabulary and IDF weights."""
    if (GOLDEN_DIR / "candidates.jsonl").exists():
        from matcher.eval.golden import load_golden
        g = load_golden(GOLDEN_DIR, verify=False)
        return [job_text(j) for j in g["jobs"]] + [candidate_text(c) for c in g["candidates"]]
    from matcher.data_gen import generate_all
    d = generate_all(42)
    return [job_text(j) for j in d["jobs"]] + [candidate_text(c) for c in d["candidates"]]


class MatchService:
    def __init__(self, matcher: HybridMatcher):
        self.matcher = matcher

    @property
    def model_version(self) -> str:
        return self.matcher.config.model_version

    @classmethod
    def load(cls) -> "MatchService":
        extract_skills("warm up")          # builds + caches the skill normalizer
        return cls(HybridMatcher().fit(_corpus()))  # fitted ONCE, never per request

    def match(self, *, resume: str, years: float, job_title: str, required: list[str],
              preferred: list[str], min_years: float | None = None, max_years: float | None = None) -> dict:
        candidate = {"candidate_id": "api", "years_exp": years, "raw_skills": [], "resume_text": resume}
        job = {"title": job_title, "description": "", "required_skills": required,
               "preferred_skills": preferred, "min_years": min_years, "max_years": max_years}
        return self.matcher.score(candidate, job)
