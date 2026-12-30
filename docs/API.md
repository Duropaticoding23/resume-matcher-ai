# Match API

Run the server (from the repo root, venv active):

    PYTHONPATH=src uvicorn matcher.api.main:app --reload      # Windows PowerShell: $env:PYTHONPATH="src"

Swagger UI: http://127.0.0.1:8000/docs   OpenAPI JSON: http://127.0.0.1:8000/openapi.json

## Endpoints
- `GET /healthz` -> `{"status": "ok", "model_version": "hybrid-v1.0"}`
- `POST /api/v1/match` -> score 0-100, matched/missing required skills, explanation, `latency_ms`, `request_id`

## Limits (violations return 422)
- `candidate_resume`: 1 to 50 KB of UTF-8 text
- `required_skills`: 1 to 100 skills; `preferred_skills`: up to 100; each skill 1 to 100 characters, not blank
- `candidate_years_exp`: number from 0 to 60 (strict: strings and booleans are rejected)
- unknown fields are rejected; optional `job_min_years` / `job_max_years` must satisfy min <= max

## Examples
curl (Windows PowerShell: use `curl.exe`):

    curl.exe -X POST http://127.0.0.1:8000/api/v1/match -H "Content-Type: application/json" -d "@examples/match_request.json"

PowerShell alternative:

    Invoke-RestMethod -Uri http://127.0.0.1:8000/api/v1/match -Method Post -ContentType "application/json" -InFile examples/match_request.json

Sample 200 response (abridged):

    {"score": 59.67, "matched_required": ["fastapi", "python", "sql"], "missing_required": ["docker"],
     "model_version": "hybrid-v1.0", "latency_ms": 6.8, "request_id": "req_8e2bc6", "capped": false, ...}

Invalid payload (years = -1) -> HTTP 422. Resume of 60,000 characters -> HTTP 422.

## Design notes
- The skill normalizer and the TF-IDF vectorizer are loaded and fitted once in the FastAPI `lifespan` startup, never per request.
- Measured on a laptop CPU (300 requests, local): p95 about 2.7 ms end to end, about 1.0 ms server-side.
