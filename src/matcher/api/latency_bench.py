"""Measure /api/v1/match latency.

    PYTHONPATH=src python -m matcher.api.latency_bench --n 100                 # in-process (TestClient)
    PYTHONPATH=src python -m matcher.api.latency_bench --n 100 --url http://127.0.0.1:8000   # live server

Percentiles use the nearest-rank method. 10 warm-up requests are excluded.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
import urllib.request

PAYLOADS = [
    {"candidate_resume": "BSCS grad skilled in Python, SQL, FastAPI, Git...", "candidate_years_exp": 1.5,
     "job_title": "Junior AI Engineer", "required_skills": ["python", "fastapi", "sql", "docker"],
     "preferred_skills": ["pytest", "redis"]},
    {"candidate_resume": "Built REST services with NodeJS and Express, PostgreSQL, Docker and AWS. " * 5,
     "candidate_years_exp": 3, "job_title": "Backend Developer",
     "required_skills": ["Node.js", "express", "postgresql", "docker"], "preferred_skills": ["aws", "redis"]},
    {"candidate_resume": "Data analyst using SQL, Excel, Pandas, Tableau and some Python. " * 8,
     "candidate_years_exp": 2, "job_title": "Data Analyst", "required_skills": ["sql", "excel", "python", "pandas"],
     "preferred_skills": ["tableau", "power-bi"]},
    {"candidate_resume": "Fresh graduate, capstone in React and JavaScript with HTML and CSS.",
     "candidate_years_exp": 0, "job_title": "Junior React Developer",
     "required_skills": ["javascript", "react", "html", "css"], "preferred_skills": ["typescript", "git"]},
    {"candidate_resume": "ML engineer: PyTorch, scikit-learn, NLP, HuggingFace, Docker, AWS. " * 20,
     "candidate_years_exp": 5, "job_title": "NLP Engineer",
     "required_skills": ["python", "pytorch", "nlp", "huggingface"], "preferred_skills": ["langchain", "fastapi"]},
]


def percentile(sorted_values: list[float], p: float) -> float:
    """Nearest-rank percentile (p in 0-100)."""
    if not sorted_values:
        raise ValueError("no values")
    rank = max(1, math.ceil(p / 100 * len(sorted_values)))
    return sorted_values[rank - 1]


def summarize(values: list[float]) -> dict:
    v = sorted(values)
    return {"p50": percentile(v, 50), "p95": percentile(v, 95), "p99": percentile(v, 99),
            "mean": sum(v) / len(v), "max": v[-1]}


def run(n: int = 100, url: str | None = None, warmup: int = 10) -> dict:
    client_ms, server_ms = [], []
    if url:
        def call(body):
            req = urllib.request.Request(url.rstrip("/") + "/api/v1/match", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                return json.load(r)
        ctx = None
    else:
        from fastapi.testclient import TestClient
        from matcher.api.main import create_app
        ctx = TestClient(create_app())
        ctx.__enter__()  # runs the lifespan startup once
        call = lambda body: ctx.post("/api/v1/match", json=body).json()  # noqa: E731
    try:
        for i in range(warmup):
            call(PAYLOADS[i % len(PAYLOADS)])
        for i in range(n):
            body = PAYLOADS[i % len(PAYLOADS)]
            t0 = time.perf_counter()
            data = call(body)
            client_ms.append((time.perf_counter() - t0) * 1000)
            server_ms.append(data["latency_ms"])
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return {"n": n, "mode": "live HTTP" if url else "in-process TestClient",
            "client": summarize(client_ms), "server": summarize(server_ms),
            "machine": f"{platform.system()} {platform.release()}, Python {platform.python_version()}, {os.cpu_count()} CPUs"}


def to_markdown(r: dict) -> str:
    rows = ["| Measurement | p50 (ms) | p95 (ms) | p99 (ms) | mean (ms) | max (ms) |", "|---|---|---|---|---|---|"]
    for label, key in (("End-to-end request (client side)", "client"), ("Server-side processing (`latency_ms`)", "server")):
        s = r[key]
        rows.append(f"| {label} | {s['p50']:.1f} | {s['p95']:.1f} | {s['p99']:.1f} | {s['mean']:.1f} | {s['max']:.1f} |")
    return f"{r['n']} requests, {r['mode']}, {r['machine']}\n\n" + "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--url", default=None)
    a = ap.parse_args()
    print(to_markdown(run(a.n, a.url)))


if __name__ == "__main__":
    main()
