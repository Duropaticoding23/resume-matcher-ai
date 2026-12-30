"""Offline benchmark: keyword baseline vs hybrid matcher on the Golden Set.

    python -m matcher.ranking.benchmark            (needs PYTHONPATH=src)

The TF-IDF vocabulary is fit on DEV-split texts only; the holdout split is
scored but never used for fitting or tuning.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from matcher.eval.golden import load_golden
from matcher.eval.metrics import ndcg_at_k, precision_at_k
from matcher.ranking.baseline import rank_keyword
from matcher.ranking.hybrid_matcher import HybridConfig, HybridMatcher, candidate_text, job_text

GOLDEN_DIR = Path(__file__).resolve().parents[3] / "data" / "eval" / "golden_v1"


def evaluate(golden_dir: str | Path = GOLDEN_DIR, config: HybridConfig | None = None) -> dict:
    g = load_golden(golden_dir)
    cands = {c["candidate_id"]: c for c in g["candidates"]}
    jobs = {j["job_id"]: j for j in g["jobs"]}
    by_job: dict[str, list[dict]] = {}
    for row in g["labels"]:
        by_job.setdefault(row["job_id"], []).append(row)

    dev_jobs = {r["job_id"] for r in g["labels"] if r["split"] == "dev"}
    corpus = [job_text(jobs[j]) for j in sorted(dev_jobs)]
    corpus += [candidate_text(cands[r["candidate_id"]]) for j in sorted(dev_jobs) for r in by_job[j]]
    matcher = HybridMatcher(config).fit(corpus)

    per_job = {}
    for jid, rows in sorted(by_job.items()):
        label_of = {r["candidate_id"]: r["label"] for r in rows}
        pool = [cands[r["candidate_id"]] for r in rows]
        base_order = [cid for cid, _ in rank_keyword(pool, jobs[jid])]
        hyb_order = [cid for cid, _ in matcher.rank(pool, jobs[jid])]
        res = {}
        for name, order in (("baseline", base_order), ("hybrid", hyb_order)):
            labels = [label_of[c] for c in order]
            res[name] = {"p5": precision_at_k(labels, 5), "ndcg10": ndcg_at_k(labels, 10)}
        per_job[jid] = {"family": rows[0]["family"], "split": rows[0]["split"], **res}

    def avg(sel, system, metric):
        vals = [v[system][metric] for v in per_job.values() if sel(v)]
        return sum(vals) / len(vals)

    groups = [("All 12 jobs", lambda v: True), ("Dev (8 jobs)", lambda v: v["split"] == "dev"),
              ("Holdout (4 jobs)", lambda v: v["split"] == "holdout")]
    groups += [(f"Family: {f}", (lambda f: lambda v: v["family"] == f)(f))
               for f in ("backend", "frontend", "data", "aiml")]
    table = [{"slice": name,
              "baseline_p5": avg(sel, "baseline", "p5"), "hybrid_p5": avg(sel, "hybrid", "p5"),
              "baseline_ndcg10": avg(sel, "baseline", "ndcg10"), "hybrid_ndcg10": avg(sel, "hybrid", "ndcg10")}
             for name, sel in groups]
    return {"model_version": matcher.config.model_version, "table": table, "per_job": per_job}


def to_markdown(result: dict) -> str:
    lines = ["| Slice | Baseline P@5 | Hybrid P@5 | Baseline NDCG@10 | Hybrid NDCG@10 |",
             "|---|---|---|---|---|"]
    for r in result["table"]:
        lines.append(f"| {r['slice']} | {r['baseline_p5']:.3f} | {r['hybrid_p5']:.3f} | "
                     f"{r['baseline_ndcg10']:.3f} | {r['hybrid_ndcg10']:.3f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(GOLDEN_DIR))
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    result = evaluate(a.golden)
    print(f"model_version: {result['model_version']}  (precision relevant = label >= 2)\n")
    print(to_markdown(result))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
