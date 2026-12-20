# RFC-001: Explainable Resume-to-Job Matching Assistant

**Status:** Draft | **Scale:** 50,000 candidates, 5,000 active jobs | **Runs on:** laptop CPU, no paid APIs

## Problem
A bare "64% Match" is a black box. Employers can't audit it and fresh graduates can't act on it. Every score must come with the reasons behind it and the next step to improve it. Target: **< 150 ms end to end** (Stage 1 < 25 ms + Stage 2 < 125 ms).

## 1. Two-Stage Architecture

```
candidate profile -> [normalize skills] -> Stage 1: Recall (top-100 jobs, < 25 ms)
                  -> Stage 2: Explainable re-rank (score 0-100 + gaps, < 125 ms) -> JSON
```

**Stage 1: fast recall.** Jobs are indexed offline in two structures:
- **Skill inverted index:** `skill_id -> [job_ids]`. A candidate's normalized skills fetch posting lists, and jobs are scored by weighted overlap (required = 1.0, preferred = 0.4). With 5,000 jobs and ~10 skills each, a lookup touches only a few thousand ids (< 5 ms).
- **Vector search (optional boost):** a small CPU embedding model (`all-MiniLM-L6-v2`, 384 dims) embeds each job once. 5,000 x 384 float32 is ~7.7 MB, so a brute-force NumPy dot product takes ~5 ms. No ANN library is needed at this scale.
- The two candidate lists are merged and cut to the **top 100 jobs**. Success metric: **Recall@100 >= 95%** against brute-force scoring of all 5,000 jobs.

**Stage 2: explainable re-ranker.** Each of the 100 jobs gets a transparent, additive score (no hidden model):

| Component | Max points | How it is computed |
|---|---|---|
| Required skills | 55 | matched_required / total_required |
| Preferred skills | 15 | matched_preferred / total_preferred |
| Experience fit | 15 | candidate years vs job range; fresh grads are not penalised on junior roles |
| Semantic similarity | 15 | cosine(resume embedding, job embedding), scaled to 0-15 |

Stage 2 also returns `missing_required` and `missing_preferred`. Cost is about 1 ms per job, so ~100 ms for 100 jobs (< 125 ms). A scikit-learn model trained on shortlist outcomes may later tune these weights, but the output stays additive and explainable.

## 2. Canonical Skill Taxonomy

Raw text is normalized in four steps: lowercase, trim, collapse whitespace, strip punctuation noise. It then goes through a versioned alias table (`taxonomy/aliases.json`). Unknown strings go to a review queue. Fuzzy matching (ratio >= 92) only *suggests* an alias for a human to approve and never merges automatically.

| Raw variants | Canonical id |
|---|---|
| `Vue3`, `Vue.js`, `VueJS` | `vue` |
| `scikit-learn`, `sklearn`, `scikit learn` | `scikit-learn` |
| `Postgres`, `PostgreSQL`, `psql` | `postgresql` |
| `Node.js`, `NodeJS`, `node js` | `nodejs` |
| `k8s`, `Kubernetes` | `kubernetes` |
| `JS`, `Javascript`, `ECMAScript` | `javascript` |
| `ML`, `Machine-Learning` | `machine-learning` |
| `C++`, `cpp` | `cpp` |
| `Golang`, `Go` | `go` |
| `Py`, `Python3`, `python` | `python` |

**Mandatory vs nice-to-have.** Each job stores `required_skills` and `preferred_skills` as separate lists. For free-text postings, phrases like "must have / required / minimum" map to required, and "plus / bonus / nice to have / preferred" map to preferred. Anything ambiguous defaults to **preferred**, so a false "missing required" never unfairly sinks a candidate. Required skills carry 55 points and preferred skills 15.

## 3. Explainable API Contract (Week 3, `POST /v1/match`)

```json
{
  "candidate_id": "C0042",
  "job_id": "J017",
  "job_title": "Backend Engineer",
  "score": 74,
  "rank": 3,
  "matched_required": ["python", "sql", "git"],
  "missing_required": ["docker"],
  "matched_preferred": ["fastapi"],
  "missing_preferred": ["postgresql", "aws"],
  "score_breakdown": {
    "required_skills":     {"points": 41.3, "max": 55},
    "preferred_skills":    {"points": 5.0,  "max": 15},
    "experience_fit":      {"points": 15.0, "max": 15},
    "semantic_similarity": {"points": 12.9, "max": 15}
  },
  "upskilling_tip": "Learn Docker basics first: it is the only required skill you are missing, and adding it would raise your score by about 14 points.",
  "retrieval_mode": "hybrid",
  "model_version": "matcher-rules-0.1.0+taxonomy-2026.01",
  "latency_ms": 118
}
```

Component points always sum to `score` (41.3 + 5.0 + 15.0 + 12.9 = 74.2, rounded to 74) and never exceed their `max`. The tip is generated from the highest-weight missing required skill. `model_version` pins both the scoring rules and the taxonomy so any score can be reproduced.

## 4. Anti-Leakage Split, Fairness & Fallback

**Chronological split.** Train on Jan-Apr, validate on May, test on Jun. A random split leaks the future: the same job's later applicants, seasonal hiring, and drifting skill demand would appear in training, and the test score would look better than real life. Chronological splitting simulates deployment, where we only know the past. The taxonomy, vectorizers and any weights are fit on the **train window only**.

**Excluded proxy features.** Scoring never uses gender, age or date of birth, name, **city** (stereotype proxy; used only as an optional user-chosen location filter, never as a score input), **university name or ranking**, photo, or marital status. Years of experience is capped at 8 so seniority cannot become an age proxy. Fairness tests: (a) swapping city or university in a resume must leave the score **unchanged**; (b) shortlist and top-100 rates are compared across city groups and fresh-grad vs experienced, flagging any group below 80% of the best group's rate (four-fifths rule).

**Fallback if the embedding model fails to load.** The service starts anyway in `retrieval_mode: "lexical_fallback"`. Stage 1 uses only the inverted index. Stage 2 drops the semantic component and rescales the other three to 100 points (required 65 / preferred 18 / experience 17). The response states the mode so users know the score is skill-based only. A health-check alert fires, and no request returns a 500 because of a missing model. If a candidate has no recognised skills, the API returns an empty match list and a message suggesting the user add skills, not a fabricated score.

## Open Questions
- Should implied skills count (e.g. Django implies Python)? Proposal: yes, via parent edges in the taxonomy, shown in the explanation.
- Calibrating semantic similarity: scale by min-max over the train window.
