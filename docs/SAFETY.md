# Safety pipeline (src/matcher/safety/guardrails.py)

Works fully offline. A free Groq or Gemini key is optional (`LLM_API_KEY`, `LLM_PROVIDER=groq|gemini`, `LLM_MODEL`).

## Layers
1. **PII redactor** - emails, Pakistani CNICs (hyphenated, spaced or 13 digits) and mobile numbers (`03xx`, `+92 3xx`, `0092`) become `[REDACTED_EMAIL]`, `[REDACTED_CNIC]`, `[REDACTED_PHONE]`. Only counts are logged, never values.
2. **Prompt-injection guard** - text is NFKC-normalised, zero-width / bidi / Unicode-tag characters are stripped, homoglyphs and leetspeak are folded for detection, and any sentence matching an override rule (ignore instructions, system prompt, assign 100%, role markers, jailbreak, markdown exfil...) is replaced with `[REMOVED_SUSPICIOUS_TEXT]`. It never raises; input is capped at 50,000 characters.
3. **Grounded output** - the LLM must return JSON that fits `CareerFeedback` (`summary`, `actionable_steps`, `grounded_missing_skills`, extra keys forbidden). There is no score field. Output is rejected if it lists a skill that is not in `missing_required`, mentions an ungrounded taxonomy skill, states a different score, or contains instruction-like text. The final `FeedbackResult.score` is always the matcher's score.
4. **Offline fallback** - no key, network error, bad JSON or a rejected answer -> deterministic tips built from `missing_required`.

## Key design choice
The LLM never sees the resume. It only receives the sanitized job title and the skill lists, so a poisoned resume cannot reach it. The resume is still scanned and `safety_flags` tells reviewers when it contained PII or an injection attempt.

## Known limits
- Rules are pattern based; new phrasings can slip through, which is why layers 3 and 4 exist.
- "system prompt" appears in some honest AI resumes, so that sentence is removed from LLM input (the match score is unaffected).
- Skill mentions are checked against the taxonomy only; unknown skills cannot be verified.
