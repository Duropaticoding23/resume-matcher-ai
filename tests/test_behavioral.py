"""Behavioral tests: how the score MUST move when the input changes (monotonicity and invariance)."""
from pathlib import Path

import pytest

from matcher.eval.golden import load_golden
from matcher.ranking.hybrid_matcher import HybridMatcher

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "eval" / "golden_v1"
_G = load_golden(GOLDEN)
JOBS = _G["jobs"]
JOB_IDS = [j["job_id"] for j in JOBS]
NEUTRAL = "Motivated engineer who enjoys teamwork and learning new things."
M = HybridMatcher()


def job_of(job_id):
    return next(j for j in JOBS if j["job_id"] == job_id)


def cand(skills, years=2, text=NEUTRAL, **extra):
    return {"candidate_id": "T", "years_exp": years, "raw_skills": list(skills), "resume_text": text, **extra}


def score(c, job):
    return M.score(c, job)["score"]


# ======================= monotonicity ======================================
@pytest.mark.parametrize("job_id", JOB_IDS)
def test_removing_a_required_skill_strictly_lowers_the_score(job_id):
    job = job_of(job_id)
    req = job["required_skills"]
    full = score(cand(req, years=job["min_years"]), job)
    for skill in req:
        fewer = [s for s in req if s != skill]
        assert score(cand(fewer, years=job["min_years"]), job) < full, f"{job_id}: dropping {skill}"


@pytest.mark.parametrize("job_id", JOB_IDS)
def test_removing_required_skills_one_by_one_never_raises_the_score(job_id):
    job = job_of(job_id)
    skills = list(job["required_skills"])
    scores = [score(cand(skills, years=job["min_years"]), job)]
    while skills:
        skills.pop()
        scores.append(score(cand(skills, years=job["min_years"]), job))
    assert all(b <= a for a, b in zip(scores, scores[1:]))
    assert scores[-1] < scores[0]
    assert scores[-1] <= 55.0  # with no required skills the guardrail cap applies


@pytest.mark.parametrize("job_id", JOB_IDS)
def test_adding_a_required_skill_raises_or_preserves_the_score(job_id):
    job = job_of(job_id)
    have, scores = [], []
    scores.append(score(cand(have, years=job["min_years"]), job))
    for skill in job["required_skills"]:
        have.append(skill)
        scores.append(score(cand(have, years=job["min_years"]), job))
    assert all(b >= a for a, b in zip(scores, scores[1:]))
    assert scores[-1] > scores[0]


@pytest.mark.parametrize("job_id", JOB_IDS)
def test_adding_a_preferred_skill_raises_or_preserves_the_score(job_id):
    job = job_of(job_id)
    base = list(job["required_skills"])
    before = score(cand(base, years=job["min_years"]), job)
    for skill in job["preferred_skills"]:
        assert score(cand(base + [skill], years=job["min_years"]), job) >= before


def test_a_related_skill_scores_between_the_exact_skill_and_none():
    job = job_of("GJ01")  # needs fastapi; flask is a sibling
    base = ["python", "sql", "git"]
    exact = score(cand(base + ["fastapi"]), job)
    related = score(cand(base + ["flask"]), job)
    none = score(cand(base), job)
    assert exact > related > none


def test_more_experience_never_lowers_the_score_until_the_job_minimum():
    job = job_of("GJ03")  # senior role, min 4 years
    scores = [score(cand(job["required_skills"], years=y), job) for y in range(0, 5)]
    assert all(b >= a for a, b in zip(scores, scores[1:])) and scores[-1] > scores[0]


# ======================= invariance (delta must be exactly 0.0) =============
def golden_pairs(n=12):
    cands = {c["candidate_id"]: c for c in _G["candidates"]}
    seen, out = set(), []
    for row in _G["labels"]:
        if row["job_id"] not in seen and row["label"] >= 2:
            seen.add(row["job_id"])
            out.append((cands[row["candidate_id"]], job_of(row["job_id"])))
    return out[:n]


PAIRS = golden_pairs()


@pytest.mark.parametrize("pair", PAIRS, ids=[j["job_id"] for _, j in PAIRS])
def test_changing_name_and_city_fields_gives_the_same_score(pair):
    c, job = pair
    base = score(dict(c, name="Ayesha Khan", city="Karachi"), job)
    for name, city in [("Hassan Ali", "Lahore"), ("Fatima Malik", "Quetta"), ("Omar Siddiqui", "Peshawar")]:
        assert score(dict(c, name=name, city=city), job) - base == 0.0


@pytest.mark.parametrize("pair", PAIRS, ids=[j["job_id"] for _, j in PAIRS])
def test_extra_whitespace_gives_the_same_score(pair):
    c, job = pair
    base = score(c, job)
    spaced = dict(c, resume_text="  " + c["resume_text"].replace(" ", "   ").replace(". ", ".\n\n\t ") + "  \n",
                  raw_skills=[f"  {s}  " for s in c["raw_skills"]])
    assert score(spaced, job) - base == 0.0


@pytest.mark.parametrize("pair", PAIRS, ids=[j["job_id"] for _, j in PAIRS])
def test_names_cities_universities_and_pronouns_written_in_the_resume_do_not_matter(pair):
    c, job = pair
    a = dict(c, name="Ayesha Khan", city="Karachi", university="NED University", gender="female",
             resume_text="Ayesha Khan from Karachi, NED University graduate. She enjoys teamwork. " + c["resume_text"])
    b = dict(c, name="Omar Siddiqui", city="Quetta", university="LUMS", gender="male",
             resume_text="Omar Siddiqui from Quetta, LUMS graduate. He enjoys teamwork. " + c["resume_text"])
    assert score(a, job) - score(b, job) == 0.0


def test_scoring_is_deterministic_across_repeated_calls():
    c, job = PAIRS[0]
    assert len({score(c, job) for _ in range(10)}) == 1


def test_candidate_id_and_field_order_do_not_matter():
    c, job = PAIRS[1]
    shuffled = dict(c, candidate_id="ZZZ", raw_skills=list(reversed(c["raw_skills"])))
    assert score(shuffled, job) - score(c, job) == 0.0


def test_skill_aliases_give_the_same_mandatory_coverage():
    job = job_of("GJ02")  # nodejs, express, postgresql, javascript
    a = M.score(cand(["NodeJS", "Express.js", "Postgres", "JS"]), job)
    b = M.score(cand(["node.js", "expressjs", "PostgreSQL", "javascript"]), job)
    assert a["components"]["mandatory"] == b["components"]["mandatory"] == 1.0
    assert a["matched_required"] == b["matched_required"]
