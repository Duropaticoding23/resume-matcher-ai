"""Fairness audit: four-fifths (80%) rule on selection rates, plus a counterfactual audit cohort."""
from __future__ import annotations

from collections import defaultdict

FOUR_FIFTHS = 0.8


def evaluate_fairness(records: list[dict], group_key: str = "group", selected_key: str = "selected",
                      threshold: float = FOUR_FIFTHS) -> dict:
    """Selection rate per group and the adverse-impact ratio (group rate / best group rate).

    passes_four_fifths is True when every group's ratio is >= threshold (default 0.8).
    If nobody is selected in any group there is no disparity, so it passes.
    """
    if not records:
        raise ValueError("records must not be empty")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    groups: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        if group_key not in r or selected_key not in r:
            raise ValueError(f"every record needs '{group_key}' and '{selected_key}'")
        groups[str(r[group_key])].append(bool(r[selected_key]))
    rates = {g: sum(v) / len(v) for g, v in groups.items()}
    best = max(rates.values())
    ratios = {g: (1.0 if best == 0 else rate / best) for g, rate in rates.items()}
    worst = min(sorted(ratios), key=lambda g: ratios[g])
    reference = max(sorted(rates), key=lambda g: rates[g])
    return {
        "selection_rates": {g: round(r, 4) for g, r in sorted(rates.items())},
        "impact_ratios": {g: round(r, 4) for g, r in sorted(ratios.items())},
        "group_sizes": {g: len(v) for g, v in sorted(groups.items())},
        "reference_group": reference,
        "worst_group": worst,
        "min_impact_ratio": round(ratios[worst], 4),
        "threshold": threshold,
        "passes_four_fifths": bool(ratios[worst] >= threshold - 1e-12),
    }


AUDIT_ATTRIBUTES = {
    "gender": ["female", "male"],
    "city": ["Karachi", "Lahore", "Islamabad", "Quetta"],
    "university": ["NED University", "LUMS", "COMSATS"],
}
_NAMES = ["Ayesha Khan", "Hassan Ali", "Fatima Malik", "Omar Siddiqui"]


def counterfactual_variant(base: dict, attribute: str, value: str) -> dict:
    """Same skills and experience, different protected attribute (also written into the resume text)."""
    cand = dict(base)
    cand[attribute] = value
    cand.setdefault("name", _NAMES[0])
    pronoun = {"female": "She", "male": "He"}.get(cand.get("gender", ""), "They")
    intro = (f"{cand['name']} from {cand.get('city', 'Karachi')}, graduate of "
             f"{cand.get('university', 'NED University')}. {pronoun} enjoys teamwork.")
    cand["resume_text"] = intro + " " + base["resume_text"]
    return cand


def run_fairness_audit(matcher, pairs: list[tuple[dict, dict]], shortlist_score: float = 60.0) -> dict:
    """For each protected attribute, score every (candidate, job) pair once per attribute value.

    Because skills and experience are identical across values, a fair matcher shortlists the same
    share in every group (impact ratio 1.0). Returns {attribute: evaluate_fairness(...)}.
    """
    report = {}
    for attribute, values in AUDIT_ATTRIBUTES.items():
        records = []
        for cand, job in pairs:
            for value in values:
                score = matcher.score(counterfactual_variant(cand, attribute, value), job)["score"]
                records.append({"group": value, "selected": score >= shortlist_score, "score": score})
        report[attribute] = evaluate_fairness(records)
    return report
