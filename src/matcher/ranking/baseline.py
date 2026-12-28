"""Baseline: plain keyword overlap (no taxonomy, no weights, no experience)."""
from __future__ import annotations

import re

# typical surface form a recruiter would type in a keyword search
SURFACE = {"cpp": "c++", "csharp": "c#", "nodejs": "node.js", "postgresql": "postgresql",
           "scikit-learn": "scikit-learn", "dotnet": ".net", "ci-cd": "ci/cd", "power-bi": "power bi",
           "machine-learning": "machine learning", "deep-learning": "deep learning",
           "computer-vision": "computer vision", "rest-api": "rest api", "spring-boot": "spring boot",
           "github-actions": "github actions", "react-native": "react native", "nextjs": "next.js",
           "express": "express.js", "huggingface": "hugging face", "aws": "aws", "gcp": "gcp"}


def _present(term: str, text: str) -> bool:
    pat = r"(?<![A-Za-z0-9_+#.])" + re.escape(term) + r"(?![A-Za-z0-9_+#])(?!\.[A-Za-z0-9])"
    return re.search(pat, text, flags=re.IGNORECASE) is not None


def keyword_score(candidate: dict, job: dict) -> float:
    """Share of the job's skill keywords found verbatim in the resume (0..1)."""
    terms = [SURFACE.get(s, s) for s in (job.get("required_skills") or []) + (job.get("preferred_skills") or [])]
    if not terms:
        return 0.0
    text = ", ".join(candidate.get("raw_skills") or []) + ". " + (candidate.get("resume_text") or "")
    return sum(_present(t, text) for t in terms) / len(terms)


def rank_keyword(candidates: list[dict], job: dict) -> list[tuple[str, float]]:
    scored = [(c["candidate_id"], keyword_score(c, job)) for c in candidates]
    return sorted(scored, key=lambda t: (-t[1], t[0]))
