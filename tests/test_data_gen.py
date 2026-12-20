import hashlib
import json
from datetime import datetime

from matcher.data_gen import generate_all, write_all


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_two_runs_seed_42_are_byte_identical(tmp_path):
    a = write_all(tmp_path / "run1", seed=42)
    b = write_all(tmp_path / "run2", seed=42)
    for name in a:
        assert _sha(a[name]) == _sha(b[name]), name


def test_different_seed_differs(tmp_path):
    a = write_all(tmp_path / "s42", seed=42)
    b = write_all(tmp_path / "s7", seed=7)
    assert _sha(a["candidates"]) != _sha(b["candidates"])


def test_counts_and_schema():
    d = generate_all(42)
    assert len(d["candidates"]) == 300
    assert len(d["jobs"]) == 60
    assert len(d["applications"]) == 1200
    assert set(d["candidates"][0]) == {"candidate_id", "city", "years_exp", "raw_skills", "resume_text"}
    assert set(d["jobs"][0]) == {"job_id", "title", "required_skills", "preferred_skills", "created_at"}
    assert set(d["applications"][0]) == {"candidate_id", "job_id", "applied_at", "shortlisted"}


def test_referential_integrity_and_unique_pairs():
    d = generate_all(42)
    cids = {c["candidate_id"] for c in d["candidates"]}
    jids = {j["job_id"] for j in d["jobs"]}
    pairs = set()
    for a in d["applications"]:
        assert a["candidate_id"] in cids and a["job_id"] in jids
        assert a["shortlisted"] in (0, 1)
        pairs.add((a["candidate_id"], a["job_id"]))
    assert len(pairs) == 1200


def test_timestamps_span_about_six_months_and_follow_job_creation():
    d = generate_all(42)
    jobs = {j["job_id"]: j["created_at"] for j in d["jobs"]}
    ts = [datetime.strptime(a["applied_at"], "%Y-%m-%dT%H:%M:%SZ") for a in d["applications"]]
    assert (max(ts) - min(ts)).days >= 150
    for a in d["applications"]:
        assert a["applied_at"] >= jobs[a["job_id"]]


def test_messiness_present():
    d = generate_all(42)
    raw = [s for c in d["candidates"] for s in c["raw_skills"]]
    assert any(s != s.strip() for s in raw), "expected padded whitespace"
    assert any(s.islower() for s in raw) and any(s.isupper() for s in raw)
    assert {"Node.js", "NodeJS"} <= set(raw)
    fresh = [c for c in d["candidates"] if c["years_exp"] == 0]
    assert len(fresh) >= 30
    assert all(len(c["raw_skills"]) <= 4 for c in fresh)


def test_both_outcomes_present():
    d = generate_all(42)
    rate = sum(a["shortlisted"] for a in d["applications"]) / 1200
    assert 0.05 < rate < 0.6


def test_jsonl_is_valid(tmp_path):
    paths = write_all(tmp_path, 42)
    for p in paths.values():
        for line in p.read_text(encoding="utf-8").splitlines():
            json.loads(line)
