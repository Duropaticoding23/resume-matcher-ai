"""Protected-attribute scrubbing: names, cities, universities and gender words never reach scoring."""
from __future__ import annotations

import re

PROTECTED_FIELDS = ("name", "city", "gender", "university")
# Gender-revealing words and titles removed from scoring text (whole words, case-insensitive).
PROTECTED_WORDS = ("he", "she", "him", "her", "hers", "his", "mr", "mrs", "miss", "male", "female",
                   "husband", "wife")
_KEEP = {"remote"}  # "Remote" is a work mode, not a place


def _terms(candidate: dict) -> list[str]:
    terms: list[str] = []
    for key in PROTECTED_FIELDS:
        value = str(candidate.get(key) or "").strip()
        if not value or value.lower() in _KEEP:
            continue
        terms.append(value)
        terms.extend(t for t in re.split(r"\W+", value) if len(t) >= 2 and t.lower() not in _KEEP)
    return sorted(set(terms), key=len, reverse=True)


def _pattern(words: list[str]) -> re.Pattern | None:
    if not words:
        return None
    alt = "|".join(r"\s+".join(re.escape(p) for p in w.split()) for w in words)
    return re.compile(rf"(?<!\w)(?:{alt})(?!\w)", re.IGNORECASE)


_WORDS = _pattern(list(PROTECTED_WORDS))


def scrub_protected(text: str, candidate: dict) -> str:
    """Remove the candidate's own protected values and gender words from `text`."""
    pattern = _pattern(_terms(candidate))
    if pattern is not None:
        text = pattern.sub(" ", text)
    return _WORDS.sub(" ", text)
