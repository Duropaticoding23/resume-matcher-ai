import json
import shutil
from pathlib import Path

import pytest

from matcher.eval.golden import load_golden
from matcher.eval.metrics import ndcg_at_k, precision_at_k
from matcher.ranking.hybrid_matcher import (COMPONENTS, DEFAULT_CONFIG_PATH, HybridMatcher,
                                            load_config)

JOB = {"title": "Backend Engineer", "description": "build robust services",
       "required_skills": ["python", "fastapi", "sql", "git"],
       "preferred_skills": ["docker", "postgresql"], "min_years": 1, "max_years": 4}


def cand(skills, years=2, text="python developer building robust services"):
    return {"candidate_id": "C1", "years_exp": years, "raw_skills": skills, "resume_text": text}


# ---- config: no magic numbers -------------------------------------------
def test_default_config_weights_sum_to_one():
    cfg = load_config()
    assert set(cfg.weights) == set(COMPONENTS)
    assert abs(sum(cfg.weights.values()) - 1.0) < 1e-9
    assert cfg.score_cap == 55.0 and cfg.min_mandatory_coverage == 0.5


def test_bad_weights_are_rejected(tmp_path):
    raw = json.loads(Path(DEFAULT_CONFIG_PATH).read_text())
    raw["weights"]["mandatory"] = 0.9
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        load_config(bad)


def test_cap_value_comes_from_config(tmp_path):
    raw = json.loads(Path(DEFAULT_CONFIG_PATH).read_text())
    raw["guardrail"]["score_cap"] = 40.0
    p = tmp_path / "c.json"
    p.write_text(json.dumps(raw))
    m = HybridMatcher(load_config(p))
    out = m.score(cand(["python"], text="Backend Engineer build robust services"), JOB)
    assert out["score"] <= 40.0


# ---- mandatory-skill cap ------------------------------------------------
def test_cap_applies_below_half_mandatory_coverage(tmp_path):
    # Shift weight away from mandatory skills so the uncapped score is far above 55,
    # then check the guardrail still pins it at the configured cap.
    raw = json.loads(Path(DEFAULT_CONFIG_PATH).read_text())
    raw["weights"] = {"mandatory": 0.2, "preferred": 0.4, "text_similarity": 0.2, "experience": 0.2}
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(raw))
    c = cand(["python", "docker", "postgresql"], years=2,
             text="Backend Engineer build robust services python docker postgresql")
    out = HybridMatcher(load_config(p)).score(c, JOB)  # 1 of 4 required = 0.25
    uncapped = sum(v["points"] for v in out["score_breakdown"].values())
    assert out["components"]["mandatory"] < 0.5
    assert uncapped > 55.0
    assert out["capped"] is True
    assert out["score"] == 55.0


def test_default_config_never_exceeds_cap_below_half_coverage():
    c = cand(["python", "docker", "postgresql"], years=2,
             text="Backend Engineer build robust services python docker postgresql")
    out = HybridMatcher().score(c, JOB)
    assert out["components"]["mandatory"] < 0.5
    assert out["score"] <= 55.0


def test_no_cap_at_exactly_half_coverage():
    c = cand(["python", "sql", "docker", "postgresql"], years=2)
    out = HybridMatcher().score(c, JOB)
    assert out["components"]["mandatory"] == 0.5
    assert out["capped"] is False
    assert out["score"] > 55.0


def test_low_coverage_without_cap_effect_keeps_raw_score():
    out = HybridMatcher().score(cand([], years=0, text="nothing relevant"), JOB)
    assert out["score"] < 55.0 and out["capped"] is False


# ---- bounds and explainability -----------------------------------------
def test_components_and_score_bounds_on_golden_pairs():
    g = load_golden(Path(__file__).resolve().parents[1] / "data" / "eval" / "golden_v1")
    jobs = {j["job_id"]: j for j in g["jobs"]}
    cands = {c["candidate_id"]: c for c in g["candidates"]}
    m = HybridMatcher()
    for row in g["labels"]:
        out = m.score(cands[row["candidate_id"]], jobs[row["job_id"]])
        assert 0.0 <= out["score"] <= 100.0
        for name in COMPONENTS:
            assert 0.0 <= out["components"][name] <= 1.0
            b = out["score_breakdown"][name]
            assert 0.0 <= b["points"] <= b["max"] + 1e-9


def test_breakdown_points_add_up_when_not_capped():
    out = HybridMatcher().score(cand(["python", "fastapi", "sql", "git", "docker"]), JOB)
    assert not out["capped"]
    total = sum(v["points"] for v in out["score_breakdown"].values())
    assert abs(total - out["score"]) < 0.05


def test_matched_missing_and_related_skills():
    out = HybridMatcher().score(cand(["Python", "Flask", "SQL"]), JOB)
    assert out["matched_required"] == ["python", "sql"]
    assert out["missing_required"] == ["fastapi", "git"]
    assert out["related_required"] == ["fastapi"]  # Flask is a sibling of FastAPI
    assert out["missing_preferred"] == ["docker", "postgresql"]


def test_alias_variants_match_job_skills():
    job = dict(JOB, required_skills=["Node.js", "scikit-learn"], preferred_skills=[])
    out = HybridMatcher().score(cand(["NodeJS", "sklearn"]), job)
    assert out["matched_required"] == ["nodejs", "scikit-learn"]
    assert out["components"]["mandatory"] == 1.0


def test_job_without_required_skills_does_not_crash_or_cap():
    job = dict(JOB, required_skills=[])
    out = HybridMatcher().score(cand(["python"]), job)
    assert out["components"]["mandatory"] == 1.0 and out["capped"] is False


# ---- experience alignment ----------------------------------------------
def test_experience_alignment_curve():
    m = HybridMatcher()
    senior = dict(JOB, min_years=4, max_years=8)
    junior = dict(JOB, min_years=0, max_years=2)
    assert m.score(cand(["python"], years=0), junior)["components"]["experience"] == 1.0
    assert m.score(cand(["python"], years=0), senior)["components"]["experience"] == 0.0
    assert m.score(cand(["python"], years=6), senior)["components"]["experience"] == 1.0
    over = m.score(cand(["python"], years=40), junior)["components"]["experience"]
    assert 0.0 < over < 1.0  # years are capped, penalty has a floor


# ---- determinism --------------------------------------------------------
def test_scoring_and_ranking_are_deterministic():
    m = HybridMatcher()
    pool = [dict(cand(["python", "sql"]), candidate_id="B"), dict(cand(["python", "sql"]), candidate_id="A"),
            dict(cand(["git"]), candidate_id="C")]
    r1, r2 = m.rank(pool, JOB), m.rank(pool, JOB)
    assert [x[0] for x in r1] == [x[0] for x in r2] == ["A", "B", "C"]  # ties broken by id
    assert r1 == r2


# ---- metrics ------------------------------------------------------------
def test_precision_at_k():
    assert precision_at_k([3, 0, 2, 1, 0], 5) == 0.4
    assert precision_at_k([3, 3], 5) == 0.4
    with pytest.raises(ValueError):
        precision_at_k([1], 0)


def test_ndcg_perfect_reversed_and_empty():
    assert ndcg_at_k([3, 2, 1, 0], 10) == 1.0
    assert ndcg_at_k([0, 1, 2, 3], 10) < 1.0
    assert ndcg_at_k([0, 0, 0], 10) == 0.0
