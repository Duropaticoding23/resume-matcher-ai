"""Cache key for LLM career advice: sha256 over canonical skills + job + versions. No PII ever enters the key."""
from __future__ import annotations

import hashlib
import json

from matcher.safety.guardrails import canonicalize, redact_pii

KEY_FORMAT = 1


def cache_key(candidate_skills, job_id: str, model_version: str, *, job_content_hash: str = "",
              taxonomy_version: str = "", prompt_version: str = "", llm_model: str = "") -> str:
    """sha256(normalized_skills + job_id + model_version [+ job/taxonomy/prompt/llm versions]).

    Skills are redacted, canonicalised (aliases merged), de-duplicated and sorted, so
    "NodeJS, Python" and "python, Node.js" share one entry. The candidate id is deliberately NOT part
    of the key: the cached value is generic skill advice, never resume text.
    """
    skills = canonicalize([redact_pii(str(s))[0] for s in candidate_skills or []])
    payload = {"fmt": KEY_FORMAT, "skills": skills, "job_id": job_id, "model_version": model_version,
               "job_content_hash": job_content_hash, "taxonomy_version": taxonomy_version,
               "prompt_version": prompt_version, "llm_model": llm_model}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return f"advice:v{KEY_FORMAT}:" + hashlib.sha256(blob.encode()).hexdigest()
