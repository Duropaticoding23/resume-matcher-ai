"""Skill normalizer: free text -> canonical skills.

    >>> extract_skills("NodeJS, Vue 3, C++, sklearn")["canonical_skills"]
    ['cpp', 'nodejs', 'scikit-learn', 'vue']

Matching uses token-boundary lookarounds, so "Go" never matches "Google"/"good",
"R" never matches "React", and "Java" never matches "JavaScript".
Very short ambiguous aliases (go, r, c) are case-sensitive: only "Go", "R", "C".
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

# src/matcher/taxonomy/normalizer.py -> repo root is parents[3]
DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"

# alias (lowercase) -> the only spelling accepted in text
CASE_SENSITIVE_ALIASES = {"go": "Go", "r": "R", "c": "C"}

# A skill must not touch letters, digits, _, +, # or a leading "." (so ".NET"
# works but "asp.net" is not split) ...
_BEFORE = r"(?<![A-Za-z0-9_+#.])"
# ... nor be followed by them, nor by ".<alnum>" (so "Python." ends a sentence
# but "node.jsx" or "go.mod" do not match).
_AFTER = r"(?![A-Za-z0-9_+#])(?!\.[A-Za-z0-9])"
# Extra guard for one-letter aliases: not glued to "&" or "-" (R&D, Go-to-market).
_CS_BEFORE = r"(?<![&\-])"
_CS_AFTER = r"(?![&\-])"


def _alias_regex(alias: str) -> str:
    """Escape an alias; any run of spaces matches any whitespace."""
    return r"\s+".join(re.escape(part) for part in alias.split(" "))


def load_taxonomy(path: str | Path | None = None) -> dict[str, list[str]]:
    """Load and validate a taxonomy file (canonical -> list of aliases)."""
    raw = json.loads(Path(path or DEFAULT_TAXONOMY_PATH).read_text(encoding="utf-8"))
    seen: dict[str, str] = {}
    clean: dict[str, list[str]] = {}
    for canonical, aliases in raw.items():
        clean[canonical] = []
        for alias in aliases:
            key = " ".join(alias.lower().split())
            if not key:
                raise ValueError(f"empty alias under '{canonical}'")
            if key in seen and seen[key] != canonical:
                raise ValueError(f"alias '{key}' maps to both '{seen[key]}' and '{canonical}'")
            seen[key] = canonical
            clean[canonical].append(key)
    return clean


class SkillNormalizer:
    def __init__(self, taxonomy: dict[str, list[str]] | None = None):
        self.taxonomy = taxonomy if taxonomy is not None else load_taxonomy()
        self.alias_to_canonical: dict[str, str] = {}
        for canonical, aliases in self.taxonomy.items():
            for alias in aliases:
                self.alias_to_canonical[" ".join(alias.lower().split())] = canonical

        ci, cs = [], []
        for alias in sorted(self.alias_to_canonical, key=len, reverse=True):  # longest first
            if alias in CASE_SENSITIVE_ALIASES:
                cs.append(_alias_regex(CASE_SENSITIVE_ALIASES[alias]))
            else:
                ci.append(_alias_regex(alias))
        self._ci = re.compile(f"{_BEFORE}(?:{'|'.join(ci)}){_AFTER}", re.IGNORECASE) if ci else None
        self._cs = (re.compile(f"{_BEFORE}{_CS_BEFORE}(?:{'|'.join(cs)}){_CS_AFTER}{_AFTER}")
                    if cs else None)

    def extract(self, text: str | None) -> dict:
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise TypeError(f"text must be str or None, got {type(text).__name__}")
        aliases: set[str] = set()
        for pattern in (self._ci, self._cs):
            if pattern is None:
                continue
            for m in pattern.finditer(text):
                aliases.add(" ".join(m.group(0).lower().split()))
        return {
            "canonical_skills": sorted({self.alias_to_canonical[a] for a in aliases}),
            "matched_aliases": sorted(aliases),
        }


@lru_cache(maxsize=1)
def _default_normalizer() -> SkillNormalizer:
    return SkillNormalizer()


def extract_skills(text: str | None) -> dict:
    """Return {"canonical_skills": [...unique, sorted...], "matched_aliases": [...]}.

    matched_aliases are the taxonomy aliases that were found (lowercased,
    unique, sorted), e.g. "sklearn" for "SKLearn". Empty or None text gives
    empty lists; any other non-str input raises TypeError.
    """
    return _default_normalizer().extract(text)


def known_skill_ids() -> frozenset[str]:
    """Canonical skill ids present in the loaded taxonomy."""
    return frozenset(_default_normalizer().taxonomy)


def contains_term(term: str, text: str) -> bool:
    """True if `term` appears in `text` as a whole token (same boundaries as extract_skills)."""
    pattern = _BEFORE + _alias_regex(" ".join(term.lower().split())) + _AFTER
    return re.search(pattern, text or "", flags=re.IGNORECASE) is not None
