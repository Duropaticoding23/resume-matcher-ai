import re

import pytest
from fastapi.testclient import TestClient

from matcher.api.main import create_app
from matcher.api.schemas import MAX_RESUME_BYTES, MAX_SKILLS

URL = "/api/v1/match"
VALID = {
    "candidate_resume": "BSCS grad skilled in Python, SQL, FastAPI, Git...",
    "candidate_years_exp": 1.5,
    "job_title": "Junior AI Engineer",
    "required_skills": ["python", "fastapi", "sql", "docker"],
    "preferred_skills": ["pytest", "redis"],
}


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:  # `with` runs the lifespan startup once
        yield c


def post(client, **overrides):
    return client.post(URL, json={**VALID, **overrides})


# ---- health + docs ------------------------------------------------------
def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": "hybrid-v1.0"}


def test_swagger_and_openapi_are_served(client):
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    assert "/api/v1/match" in spec["paths"] and "/healthz" in spec["paths"]


# ---- valid matches ------------------------------------------------------
def test_valid_match_contract(client):
    r = post(client)
    assert r.status_code == 200
    d = r.json()
    assert d["matched_required"] == ["fastapi", "python", "sql"]
    assert d["missing_required"] == ["docker"]
    assert 0.0 <= d["score"] <= 100.0
    assert d["model_version"] == "hybrid-v1.0"
    assert d["latency_ms"] >= 0
    assert re.fullmatch(r"req_[0-9a-f]{6}", d["request_id"])
    assert r.headers["x-request-id"] == d["request_id"]
    assert set(d["score_breakdown"]) == {"mandatory", "preferred", "text_similarity", "experience"}


def test_aliases_and_literal_skills_are_matched(client):
    d = post(client, candidate_resume="Built APIs with NodeJS and wrote tests in Pytest",
             required_skills=["Node.js", "pytest"], preferred_skills=[]).json()
    assert d["matched_required"] == ["nodejs", "pytest"]
    assert d["missing_required"] == []


def test_mandatory_cap_applies_through_the_api(client):
    d = post(client, candidate_resume="Marketing graduate who loves teamwork",
             required_skills=["python", "fastapi", "sql", "docker"], preferred_skills=[]).json()
    assert d["score"] <= 55.0


def test_same_request_gives_same_score(client):
    a, b = post(client).json(), post(client).json()
    assert a["score"] == b["score"] and a["request_id"] != b["request_id"]


def test_vectorizer_is_fitted_once_at_startup_not_per_request():
    with TestClient(create_app()) as c:
        matcher = c.app.state.service.matcher
        before = matcher._vectorizer
        assert before is not None
        for _ in range(3):
            assert post(c).status_code == 200
        assert matcher._vectorizer is before


def test_optional_job_year_range_changes_experience(client):
    junior = post(client, job_min_years=0, job_max_years=2, candidate_years_exp=0).json()
    senior = post(client, job_min_years=5, job_max_years=8, candidate_years_exp=0).json()
    assert junior["score_breakdown"]["experience"]["points"] == 10.0
    assert senior["score_breakdown"]["experience"]["points"] == 0.0


# ---- invalid payloads -> 422 --------------------------------------------
def test_missing_required_field_is_422(client):
    body = dict(VALID)
    del body["job_title"]
    assert client.post(URL, json=body).status_code == 422


def test_422_body_lists_the_problem(client):
    r = post(client, candidate_years_exp=-1)
    assert r.status_code == 422
    assert any("candidate_years_exp" in str(e["loc"]) for e in r.json()["detail"])


@pytest.mark.parametrize("override", [
    {"candidate_resume": ""},
    {"candidate_resume": "   "},
    {"candidate_years_exp": -0.5},
    {"candidate_years_exp": 61},
    {"candidate_years_exp": "1.5"},        # strict: no string -> float coercion
    {"candidate_years_exp": True},
    {"job_title": ""},
    {"job_title": "x" * 201},
    {"required_skills": []},
    {"required_skills": "python"},
    {"required_skills": ["python", ""]},
    {"required_skills": ["python", "   "]},
    {"required_skills": ["python", 5]},
    {"preferred_skills": None},
    {"required_skills": ["s" * 101]},
    {"job_min_years": 5, "job_max_years": 2},
    {"unexpected_field": 1},
])
def test_invalid_payloads_are_422(client, override):
    assert post(client, **override).status_code == 422


def test_non_json_and_wrong_method(client):
    assert client.post(URL, content="not json", headers={"content-type": "application/json"}).status_code == 422
    assert client.get(URL).status_code == 405
    assert client.get("/nope").status_code == 404


# ---- oversized inputs ---------------------------------------------------
def test_more_than_100_required_skills_is_422(client):
    ok = post(client, required_skills=[f"skill{i}" for i in range(MAX_SKILLS)])
    assert ok.status_code == 200
    too_many = post(client, required_skills=[f"skill{i}" for i in range(MAX_SKILLS + 1)])
    assert too_many.status_code == 422


def test_more_than_100_preferred_skills_is_422(client):
    assert post(client, preferred_skills=[f"s{i}" for i in range(MAX_SKILLS + 1)]).status_code == 422


def test_resume_size_limit_is_50kb_of_utf8(client):
    assert post(client, candidate_resume="a" * MAX_RESUME_BYTES).status_code == 200
    assert post(client, candidate_resume="a" * (MAX_RESUME_BYTES + 1)).status_code == 422
    # 30,000 characters but 60,000 bytes
    assert post(client, candidate_resume="é" * 30000).status_code == 422
