# Evaluation and behavioral gate

Run everything: `PYTHONPATH=src pytest -v` (also runs on every pull request via `.github/workflows/ci.yml`).

| Gate | File | What it enforces |
|---|---|---|
| Ranking metrics | `tests/test_eval_gate.py` | On the frozen Golden Set the hybrid matcher must reach NDCG@10 >= 0.80 and Precision@5 >= 0.75 overall, on dev, on the frozen holdout, in every role family, and NDCG@10 >= 0.80 for every single job. A deliberately broken config must fail the gate. |
| Monotonicity | `tests/test_behavioral.py` | Removing a required skill strictly lowers the score; adding a required or preferred skill never lowers it; a related skill (Flask for FastAPI) scores between the exact skill and none. |
| Invariance | `tests/test_behavioral.py` | Name, city, university, pronouns and extra whitespace change the score by exactly 0.0. |
| Fairness | `tests/test_fairness_gate.py` | `evaluate_fairness(...)["passes_four_fifths"]` is True on the counterfactual audit cohort (same skills, different gender / city / university); a biased scorer must fail it. |
| Guardrails | `tests/test_fairness_gate.py` | Injection strings (10 attack styles, placed before and after the resume) and PII values never change a numeric score. |
| API contract | `tests/test_api_contract.py` | `/healthz`, valid `/api/v1/match`, structured 422 errors, oversized inputs, OpenAPI docs. |

How it works: before scoring, the matcher removes injection sentences and PII from the resume text and scrubs the candidate's own name, city, university and gender words (`src/matcher/safety/protected.py`). Skills, experience and the job decide the score.

Tolerance note: on the aiml slice the keyword baseline is already perfect (1.000 vs 0.998), so "hybrid not worse than baseline" uses a 0.01 tolerance and "hybrid beats baseline" is checked overall (>= 0.03 NDCG@10).
