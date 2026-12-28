import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from matcher.eval.golden import JOBS, generate_golden, load_golden, verify_manifest, write_golden
from matcher.ranking.benchmark import evaluate
from matcher.taxonomy.normalizer import extract_skills

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "eval" / "golden_v1"
SPEC = {s[0]: s for s in JOBS}


def _g():
    return load_golden(GOLDEN)


def test_manifest_checksums_match_committed_files():
    verify_manifest(GOLDEN)


def test_regenerating_with_seed_42_reproduces_committed_hashes(tmp_path):
    new = write_golden(tmp_path / "again")
    old = json.loads((GOLDEN / "MANIFEST.json").read_text())
    assert new["sha256"] == old["sha256"]


def test_tampering_is_detected(tmp_path):
    copy = tmp_path / "g"
    shutil.copytree(GOLDEN, copy)
    with open(copy / "labels.jsonl", "a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(ValueError):
        verify_manifest(copy)


def test_composition_matches_spec():
    L = _g()["labels"]
    assert len(L) == 120
    assert Counter(x["label"] for x in L) == {0: 36, 1: 28, 2: 32, 3: 24}
    assert Counter(x["family"] for x in L) == {"backend": 30, "frontend": 30, "data": 30, "aiml": 30}
    assert sum(1 for x in L if x["hard_negative"]) / len(L) >= 0.20
    assert sum(x["fresh_grad"] for x in L) / len(L) >= 0.25
    assert sum(1 for x in L if x["fresh_grad"] and x["label"] >= 2) >= 5
    assert sum(x["alias_heavy"] for x in L) / len(L) >= 0.30
    assert {"short", "medium", "long"} <= {x["length"] for x in L}


def test_split_is_by_job_and_every_job_has_a_relevant_candidate():
    L = _g()["labels"]
    splits = {}
    for x in L:
        splits.setdefault(x["job_id"], set()).add(x["split"])
    assert all(len(v) == 1 for v in splits.values())  # no job in both splits
    assert Counter(next(iter(v)) for v in splits.values()) == {"dev": 8, "holdout": 4}
    for jid in splits:
        rows = [x for x in L if x["job_id"] == jid]
        assert len(rows) == 10 and any(x["label"] >= 2 for x in rows)


def test_normalizer_recovers_exactly_the_intended_skills():
    g = _g()
    cands = {c["candidate_id"]: c for c in g["candidates"]}
    for x in g["labels"]:
        c = cands[x["candidate_id"]]
        text = ", ".join(c["raw_skills"]) + ". " + c["resume_text"]
        assert extract_skills(text)["canonical_skills"] == x["intended_skills"], x["candidate_id"]


def test_labels_follow_the_rubric():
    g = _g()
    cands = {c["candidate_id"]: c for c in g["candidates"]}
    for x in g["labels"]:
        _, _, _, req, _, core, swap, lo, hi, _, _ = SPEC[x["job_id"]]
        have = set(x["intended_skills"])
        cov = len(have & set(req)) / len(req)
        years = cands[x["candidate_id"]]["years_exp"]
        if x["label"] == 3:
            assert cov >= 0.9 and x["evidence"] and years >= lo
        elif x["label"] == 2:
            assert 0.6 <= cov < 0.9
            assert set(core) - ({swap[0]} if swap else set()) <= have
        elif x["label"] == 1:
            assert cov < 0.6 or (x["kind"] == "seniority_mismatch" and years <= lo - 3)
        else:
            assert not (set(core) & have)


def test_hybrid_beats_keyword_baseline_on_golden_set():
    t = {r["slice"]: r for r in evaluate(GOLDEN)["table"]}
    allj = t["All 12 jobs"]
    assert allj["hybrid_ndcg10"] > allj["baseline_ndcg10"]
    assert allj["hybrid_p5"] >= allj["baseline_p5"]


def test_checksum_ignores_windows_line_endings(tmp_path):
    copy = tmp_path / "g"
    shutil.copytree(GOLDEN, copy)
    for f in copy.glob("*.jsonl"):
        f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    verify_manifest(copy)  # CRLF checkout must not break the frozen-file check

