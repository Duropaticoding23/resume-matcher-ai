"""Offline ranking-metric gate: fails the build if match quality regresses on the Golden Set."""
import dataclasses
import math
import random
from pathlib import Path

import pytest

from matcher.eval.metrics import ndcg_at_k, precision_at_k
from matcher.ranking.benchmark import evaluate
from matcher.ranking.hybrid_matcher import load_config

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "eval" / "golden_v1"
NDCG_GATE = 0.80
P5_GATE = 0.75


@pytest.fixture(scope="module")
def result():
    return evaluate(GOLDEN)


def row(result, name):
    return next(r for r in result["table"] if r["slice"] == name)


# ---- the gate ------------------------------------------------------------
def test_overall_ndcg_at_10_gate(result):
    assert row(result, "All 12 jobs")["hybrid_ndcg10"] >= NDCG_GATE


def test_overall_precision_at_5_gate(result):
    assert row(result, "All 12 jobs")["hybrid_p5"] >= P5_GATE


@pytest.mark.parametrize("split", ["Dev (8 jobs)", "Holdout (4 jobs)"])
def test_gate_holds_on_dev_and_on_frozen_holdout(result, split):
    r = row(result, split)
    assert r["hybrid_ndcg10"] >= NDCG_GATE and r["hybrid_p5"] >= P5_GATE


@pytest.mark.parametrize("family", ["backend", "frontend", "data", "aiml"])
def test_gate_holds_for_every_role_family(result, family):
    r = row(result, f"Family: {family}")
    assert r["hybrid_ndcg10"] >= NDCG_GATE and r["hybrid_p5"] >= P5_GATE


def test_every_single_job_clears_the_ndcg_gate(result):
    worst = min(result["per_job"].items(), key=lambda kv: kv[1]["hybrid"]["ndcg10"])
    assert worst[1]["hybrid"]["ndcg10"] >= NDCG_GATE, worst[0]


def test_hybrid_is_not_meaningfully_worse_than_keyword_baseline_on_any_slice(result):
    tolerance = 0.01  # the baseline is already near-perfect on some slices (e.g. aiml 1.000 vs 0.998)
    for r in result["table"]:
        assert r["hybrid_ndcg10"] >= r["baseline_ndcg10"] - tolerance, r["slice"]
        assert r["hybrid_p5"] >= r["baseline_p5"] - tolerance, r["slice"]


def test_hybrid_clearly_beats_keyword_baseline_overall(result):
    r = row(result, "All 12 jobs")
    assert r["hybrid_ndcg10"] - r["baseline_ndcg10"] >= 0.03


def test_gate_catches_a_regressed_configuration():
    """A matcher that ignores skills (weight moved to text and experience) must FAIL the gate."""
    good = load_config()
    broken = dataclasses.replace(good, weights={"mandatory": 0.0, "preferred": 0.0,
                                                "text_similarity": 0.5, "experience": 0.5},
                                 min_mandatory_coverage=0.0)
    r = row(evaluate(GOLDEN, config=broken), "All 12 jobs")
    assert r["hybrid_ndcg10"] < NDCG_GATE or r["hybrid_p5"] < P5_GATE


# ---- the metric formulas themselves ---------------------------------------
def reference_ndcg(labels, k):
    """DCG@K = sum((2**rel - 1) / log2(rank + 1)), NDCG@K = DCG@K / IDCG@K."""
    dcg = lambda xs: sum((2 ** rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(xs[:k], start=1))  # noqa: E731
    ideal = dcg(sorted(labels, reverse=True))
    return dcg(labels) / ideal if ideal else 0.0


def test_known_ndcg_value_matches_hand_calculation():
    labels = [3, 2, 3, 0, 1, 2]
    dcg = 7 / math.log2(2) + 3 / math.log2(3) + 7 / math.log2(4) + 0 + 1 / math.log2(6) + 3 / math.log2(7)
    idcg = 7 / math.log2(2) + 7 / math.log2(3) + 3 / math.log2(4) + 3 / math.log2(5) + 1 / math.log2(6)
    assert ndcg_at_k(labels, 10) == pytest.approx(dcg / idcg, abs=1e-12)
    assert ndcg_at_k(labels, 10) == pytest.approx(0.9488, abs=1e-3)


def test_metric_matches_independent_reference_on_random_rankings():
    rng = random.Random(7)
    for _ in range(200):
        labels = [rng.randint(0, 3) for _ in range(rng.randint(1, 12))]
        k = rng.choice([1, 3, 5, 10])
        assert ndcg_at_k(labels, k) == pytest.approx(reference_ndcg(labels, k), abs=1e-12)


def test_perfect_ranking_scores_one_and_worst_ranking_scores_less():
    assert ndcg_at_k([3, 3, 2, 1, 0], 10) == pytest.approx(1.0)
    assert ndcg_at_k([0, 1, 2, 3, 3], 10) < 0.7


def test_precision_at_5_counts_labels_two_and_three_as_relevant():
    assert precision_at_k([3, 2, 1, 0, 2, 3], 5) == pytest.approx(0.6)
