# Cut API Latency and Token Costs: Engineering Brief

Scale: 100,000 candidate match page views per month, 20 jobs listed per view, 2 jobs clicked per view on average.
Reference rates: LLM call = 900 input + 250 output tokens at $0.15 / $0.60 per 1M tokens = **$0.000285 per call**. VPS = $25 per month.

## 1. Measured local latency (100 requests to POST /api/v1/match)

Command: `PYTHONPATH=src python -m matcher.api.latency_bench --n 100 --url http://127.0.0.1:8000`
10 warm-up requests excluded, 5 rotating realistic payloads, nearest-rank percentiles.

| Measurement | p50 | p95 | p99 | mean | max |
|---|---|---|---|---|---|
| End-to-end request, live HTTP (ms) | 2.4 | 2.7 | 3.0 | 2.4 | 3.2 |
| Server-side processing, `latency_ms` (ms) | 1.0 | 1.3 | 1.4 | 1.0 | 1.4 |

Machine: MEASURED_ON_MACHINE_PLACEHOLDER
Result: the matcher path is about 2.7 ms p95 end to end, far below the 12 ms p95 reference and the 150 ms target. The matcher is never the bottleneck; the LLM call (about 900 ms p95) is 300+ times slower, so LLM usage is the only thing worth optimising.

## 2. Monthly cost: before vs after

| Architecture | LLM calls per month | Input / output tokens | LLM cost | + VPS | Total |
|---|---|---|---|---|---|
| (a) Naive eager: LLM for all 20 jobs on every search | 2,000,000 | 1.8B / 0.5B | $570.00 | $25 | **$595.00** |
| (b1) Tiered lazy: LLM only on the 2 clicked jobs | 200,000 | 180M / 50M | $57.00 | $25 | $82.00 |
| (b2) Tiered lazy + 45% cache hit rate | 110,000 | 99M / 27.5M | **$31.35** | $25 | **$56.35** |

Math: naive = 100,000 x 20 = 2,000,000 calls x $0.000285 = $570.00. Lazy = 100,000 x 2 = 200,000 calls x $0.000285 = $57.00. With cache = 200,000 x (1 - 0.45) = 110,000 calls x $0.000285 = $31.35.
Savings: LLM spend falls by $538.65 (94.5%); total bill falls from $595.00 to $56.35 (90.5%). Tokens sent to the provider fall by 94.5%.

Sensitivity to cache hit rate (LLM spend per month): 0% = $57.00, 25% = $42.75, 45% = $31.35, 70% = $17.10.

User-facing latency: the search page needs no LLM at all (about 3 ms instead of 900 ms or more, and no 20-way fan-out against provider rate limits). A clicked job costs a cache lookup on a hit and about 900 ms p95 on a miss, so about 500 ms on average at 45% hits (assuming 5 ms for a hit and 900 ms for a miss). To hide even that, show the free deterministic tips immediately and swap in the LLM text when it arrives.

## 3. Cache key, invalidation and safety rules

Key: `advice:v1:` + sha256 of a canonical JSON object holding the sorted, alias-merged candidate skills, `job_id`, `model_version`, plus `job_content_hash`, `taxonomy_version`, `prompt_version` and `llm_model` (`src/matcher/api/cache_key.py`).
- Skills are redacted for PII, canonicalised (NodeJS and Node.js are one skill), de-duplicated and sorted, so equivalent profiles share one entry and raise the hit rate.
- JSON with sorted keys prevents field-boundary collisions.
- The candidate id, resume text, name, email, phone and CNIC are never in the key.

Why one user can never see another user's private data: the cached value is generic advice generated only from a skill set plus a job, and the LLM never sees the resume. Two users with identical skills and the same job legitimately get the same text. Rule: if advice is ever personalised with resume details, it must not be shared: add the user id to the key, or do not cache it.

What may be cached: only advice that passed schema and grounding validation. Never cache fallback output, errors, timeouts or rejected answers. Never cache the numeric score: it is recomputed by the matcher on every request, and cached text must not contain a score.

Invalidate (purge or let the key change) when:
1. The job is edited, closed or reposted: the job content hash changes the key, and closing also purges the `job_id` entries.
2. `model_version` changes (weights, cap or experience curve).
3. The skill taxonomy changes (aliases alter normalised skills): bump `taxonomy_version`.
4. The prompt template, guardrail rules or LLM model change: bump `prompt_version` or `llm_model`.
5. A safety incident (new injection pattern or PII leak): flush everything.
6. TTL: expire entries after 7 days as a backstop against any missed event.

Operations: use a single-flight lock so a popular expired key triggers one LLM call, not hundreds; store about 1.2 KB per entry (at most about 130 MB for 110,000 misses per month); keep the cache server-side only and never use a key as an access token; track hit rate, LLM calls per day and spend against a daily budget cap, falling back to deterministic tips when the cap is reached.
