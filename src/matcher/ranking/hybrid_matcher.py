"""Hybrid explainable matcher.

final_score = (w_mandatory * mandatory_coverage
             + w_preferred * preferred_coverage
             + w_text      * tfidf_cosine
             + w_exp       * experience_alignment) * 100
with a guardrail: mandatory_coverage < min_mandatory_coverage -> score <= score_cap.

All numbers (weights, cap, sibling credit, experience curve) live in
configs/hybrid_config.json; nothing is hard-coded here.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer

from matcher.safety.guardrails import strip_for_scoring
from matcher.safety.protected import scrub_protected
from matcher.taxonomy.normalizer import contains_term, extract_skills, known_skill_ids

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "hybrid_config.json"
COMPONENTS = ("mandatory", "preferred", "text_similarity", "experience")


@dataclass(frozen=True)
class HybridConfig:
    model_version: str
    weights: dict
    min_mandatory_coverage: float
    score_cap: float
    score_scale: float
    sibling_credit: float
    sibling_groups: tuple
    exp_cap_years: float
    exp_decay_per_year: float
    exp_floor: float
    sublinear_tf: bool
    empty_preferred_value: float
    sanitize_text: bool = True


def load_config(path: str | Path | None = None) -> HybridConfig:
    raw = json.loads(Path(path or DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))
    weights = raw["weights"]
    if set(weights) != set(COMPONENTS):
        raise ValueError(f"weights must have exactly these keys: {COMPONENTS}")
    if any(w < 0 for w in weights.values()):
        raise ValueError("weights must be non-negative")
    if abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError(f"weights must sum to 1.0, got {sum(weights.values())}")
    g = raw["guardrail"]
    if not 0.0 <= g["min_mandatory_coverage"] <= 1.0:
        raise ValueError("min_mandatory_coverage must be in [0, 1]")
    scale = float(raw["score_scale"])
    if not 0.0 <= g["score_cap"] <= scale:
        raise ValueError("score_cap must be within [0, score_scale]")
    e = raw["experience"]
    return HybridConfig(
        model_version=raw["model_version"],
        weights=dict(weights),
        min_mandatory_coverage=float(g["min_mandatory_coverage"]),
        score_cap=float(g["score_cap"]),
        score_scale=scale,
        sibling_credit=float(raw["sibling_credit"]),
        sibling_groups=tuple(tuple(x) for x in raw["sibling_groups"]),
        exp_cap_years=float(e["cap_years"]),
        exp_decay_per_year=float(e["above_max_decay_per_year"]),
        exp_floor=float(e["above_max_floor"]),
        sublinear_tf=bool(raw["text"]["sublinear_tf"]),
        empty_preferred_value=float(raw["empty_preferred_value"]),
        sanitize_text=bool(raw.get("safety", {}).get("sanitize_resume_text", True)),
    )


def normalize_skill_list(items: Iterable[str]) -> list[str]:
    """Raw skill strings -> unique sorted canonical ids (unknown strings kept lowercased)."""
    out: set[str] = set()
    for item in items or []:
        found = extract_skills(item)["canonical_skills"]
        out.update(found if found else [item.strip().lower()] if item and item.strip() else [])
    return sorted(out)


def candidate_text(candidate: dict) -> str:
    return ", ".join(candidate.get("raw_skills") or []) + ". " + (candidate.get("resume_text") or "")


def job_text(job: dict) -> str:
    parts = [job.get("title", ""), job.get("description", ""),
             " ".join(job.get("required_skills") or []), " ".join(job.get("preferred_skills") or [])]
    return " ".join(p for p in parts if p)


class HybridMatcher:
    def __init__(self, config: HybridConfig | None = None):
        self.config = config or load_config()
        self._sibling_of: dict[str, set[str]] = {}
        for group in self.config.sibling_groups:
            for s in group:
                self._sibling_of.setdefault(s, set()).update(set(group) - {s})
        self._vectorizer: TfidfVectorizer | None = None

    # ---- text similarity -------------------------------------------------
    def fit(self, corpus: Iterable[str]) -> "HybridMatcher":
        """Fit TF-IDF on a corpus (use training-window texts only)."""
        self._vectorizer = TfidfVectorizer(sublinear_tf=self.config.sublinear_tf)
        self._vectorizer.fit(list(corpus))
        return self

    def _cosine(self, a: str, b: str) -> float:
        vec = self._vectorizer
        if vec is None:  # not fitted: fit on the pair itself (deterministic fallback)
            vec = TfidfVectorizer(sublinear_tf=self.config.sublinear_tf).fit([a, b])
        m = vec.transform([a, b])
        # rows are L2-normalised, so the dot product is the cosine similarity
        return float(min(1.0, max(0.0, (m[0].multiply(m[1])).sum())))

    def _scoring_text(self, candidate: dict) -> str:
        """Candidate text as the scorer sees it: injections and PII removed, protected attributes scrubbed."""
        text = candidate_text(candidate)
        if self.config.sanitize_text:
            text = strip_for_scoring(text)
        return scrub_protected(text, candidate)

    # ---- components ------------------------------------------------------
    def _experience(self, years: float, job: dict) -> float:
        lo, hi = job.get("min_years"), job.get("max_years")
        if lo is None and hi is None:
            return 1.0
        c = self.config
        y = min(max(float(years or 0), 0.0), c.exp_cap_years)
        lo = 0.0 if lo is None else float(lo)
        hi = float("inf") if hi is None else float(hi)
        if y < lo:
            return max(0.0, 1.0 - (lo - y) / max(lo, 1.0))
        if y > hi:
            return max(c.exp_floor, 1.0 - c.exp_decay_per_year * (y - hi))
        return 1.0

    def _coverage(self, wanted: list[str], have: set[str], use_siblings: bool):
        matched, related, missing = [], [], []
        credit = 0.0
        for skill in wanted:
            if skill in have:
                matched.append(skill)
                credit += 1.0
            elif use_siblings and (self._sibling_of.get(skill, set()) & have):
                related.append(skill)
                missing.append(skill)
                credit += self.config.sibling_credit
            else:
                missing.append(skill)
        return matched, related, missing, credit

    # ---- public API ------------------------------------------------------
    def score(self, candidate: dict, job: dict) -> dict:
        c = self.config
        text = self._scoring_text(candidate)
        have = set(extract_skills(text)["canonical_skills"])
        required = normalize_skill_list(job.get("required_skills"))
        preferred = [s for s in normalize_skill_list(job.get("preferred_skills")) if s not in required]
        # Skills the taxonomy does not know (e.g. "pytest") can only be matched literally.
        known = known_skill_ids()
        have |= {s for s in required + preferred if s not in known and contains_term(s, text)}

        m_match, m_related, m_missing, m_credit = self._coverage(required, have, True)
        p_match, _, p_missing, p_credit = self._coverage(preferred, have, False)
        mandatory = m_credit / len(required) if required else 1.0
        preferred_cov = p_credit / len(preferred) if preferred else c.empty_preferred_value
        text_sim = self._cosine(text, job_text(job))
        experience = self._experience(candidate.get("years_exp", 0), job)

        comps = {"mandatory": mandatory, "preferred": preferred_cov,
                 "text_similarity": text_sim, "experience": experience}
        comps = {k: min(1.0, max(0.0, v)) for k, v in comps.items()}
        raw = sum(c.weights[k] * comps[k] for k in COMPONENTS) * c.score_scale
        capped = mandatory < c.min_mandatory_coverage and raw > c.score_cap
        final = min(raw, c.score_cap) if mandatory < c.min_mandatory_coverage else raw
        final = min(c.score_scale, max(0.0, final))
        return {
            "score": round(final, 2),
            "matched_required": m_match,
            "missing_required": m_missing,
            "related_required": m_related,
            "matched_preferred": p_match,
            "missing_preferred": p_missing,
            "components": {k: round(v, 4) for k, v in comps.items()},
            "score_breakdown": {k: {"points": round(c.weights[k] * comps[k] * c.score_scale, 2),
                                    "max": round(c.weights[k] * c.score_scale, 2)} for k in COMPONENTS},
            "capped": capped,
            "model_version": c.model_version,
        }

    def rank(self, candidates: list[dict], job: dict) -> list[tuple[str, dict]]:
        scored = [(cand["candidate_id"], self.score(cand, job)) for cand in candidates]
        return sorted(scored, key=lambda t: (-t[1]["score"], t[0]))
