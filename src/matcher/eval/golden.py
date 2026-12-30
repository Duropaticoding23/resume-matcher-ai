"""Golden Evaluation Set v1 (synthetic, frozen, checksummed).

Built from the Week 2 spec: 12 jobs (3 per family) x 10 candidates = 120 graded
pairs, labels 0-3 assigned BY CONSTRUCTION from the rubric (never from the
ranker's score). Files: jobs.jsonl, candidates.jsonl, labels.jsonl, MANIFEST.json.
Run:  python -m matcher.eval.golden --out data/eval/golden_v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from matcher.taxonomy.normalizer import load_taxonomy

SEED = 42
RUBRIC_VERSION = "1.0"
GOLDEN_FILES = ("jobs.jsonl", "candidates.jsonl", "labels.jsonl")
CITIES = ["Karachi", "Lahore", "Islamabad", "Peshawar", "Multan", "Quetta", "Faisalabad", "Remote"]
FIXED_CASE = {"go": "Go", "r": "R", "c": "C"}

FAMILY_WORD = {"backend": "backend services and APIs", "frontend": "responsive user interfaces",
               "data": "data pipelines and reporting", "aiml": "predictive systems"}
FAMILY_NAME = {"backend": "backend", "frontend": "frontend", "data": "data", "aiml": "applied AI"}
EASY_NEG = {"backend": ["react", "css", "html", "tableau"], "frontend": ["pandas", "tableau", "excel", "power-bi"],
            "data": ["react", "css", "html", "nodejs"], "aiml": ["react", "css", "nodejs", "php"]}

# (job_id, family, title, required, preferred, core, swap(req->sibling) or None,
#  min_years, max_years, wrong_stack, adjacent)
JOBS = [
    ("GJ01", "backend", "Junior Python Backend Engineer", ["python", "fastapi", "sql", "git"],
     ["docker", "postgresql", "ci-cd"], ["python", "sql"], ("fastapi", "flask"), 0, 2,
     ["java", "spring-boot", "jenkins", "mysql"], ["pandas", "numpy", "excel"]),
    ("GJ02", "backend", "Node.js Backend Developer", ["javascript", "nodejs", "express", "postgresql"],
     ["docker", "redis", "aws"], ["javascript", "nodejs"], ("postgresql", "mysql"), 1, 3,
     ["csharp", "dotnet", "php"], ["html", "css", "react"]),
    ("GJ03", "backend", "Senior Python Backend Engineer", ["python", "django", "postgresql", "docker", "aws"],
     ["kafka", "kubernetes", "redis"], ["python", "django"], ("aws", "gcp"), 4, 8,
     ["java", "spring-boot", "jenkins", "php"], ["pandas", "numpy", "scikit-learn"]),
    ("GJ04", "frontend", "Junior React Developer", ["javascript", "react", "html", "css"],
     ["typescript", "git", "tailwind"], ["javascript", "react"], ("react", "vue"), 0, 2,
     ["php", "mysql", "ruby", "java"], ["git", "tailwind", "typescript"]),
    ("GJ05", "frontend", "Vue.js Frontend Developer", ["javascript", "vue", "css", "git"],
     ["typescript", "tailwind", "nextjs"], ["javascript", "vue"], ("vue", "angular"), 1, 3,
     ["java", "android", "kotlin"], ["html", "typescript", "tailwind"]),
    ("GJ06", "frontend", "Senior Frontend Engineer", ["typescript", "react", "nextjs", "html", "css"],
     ["redux", "git", "tailwind"], ["typescript", "react"], ("react", "svelte"), 4, 8,
     ["php", "mysql", "ruby"], ["javascript", "git", "tailwind"]),
    ("GJ07", "data", "Junior Data Analyst", ["sql", "excel", "python", "pandas"],
     ["tableau", "power-bi", "git"], ["sql", "python"], None, 0, 2,
     ["java", "spring-boot", "php"], ["excel", "tableau", "power-bi"]),
    ("GJ08", "data", "Data Engineer (ETL)", ["python", "sql", "airflow", "postgresql"],
     ["spark", "kafka", "docker"], ["python", "sql"], ("postgresql", "mysql"), 1, 3,
     ["javascript", "react", "html"], ["excel", "tableau", "power-bi"]),
    ("GJ09", "data", "Senior Data Engineer", ["python", "sql", "spark", "airflow", "aws"],
     ["kafka", "terraform", "docker"], ["python", "sql"], ("aws", "gcp"), 4, 8,
     ["javascript", "react", "php"], ["excel", "tableau", "power-bi"]),
    ("GJ10", "aiml", "Junior Machine Learning Engineer", ["python", "scikit-learn", "pandas", "numpy", "git"],
     ["pytorch", "docker", "sql"], ["python", "scikit-learn"], ("scikit-learn", "xgboost"), 0, 2,
     ["java", "spring-boot", "mysql"], ["excel", "sql", "tableau"]),
    ("GJ11", "aiml", "NLP Engineer", ["python", "pytorch", "nlp", "huggingface"],
     ["langchain", "docker", "fastapi"], ["python", "nlp"], ("pytorch", "tensorflow"), 1, 3,
     ["php", "mysql", "html"], ["pandas", "excel", "sql"]),
    ("GJ12", "aiml", "Senior Machine Learning Engineer", ["python", "pytorch", "machine-learning", "docker", "aws"],
     ["kubernetes", "airflow", "kafka"], ["python", "machine-learning"], ("pytorch", "tensorflow"), 4, 8,
     ["java", "spring-boot", "jenkins"], ["pandas", "numpy", "excel"]),
]
HOLDOUT = {"GJ02", "GJ05", "GJ08", "GJ11"}

# per job: list of (label, kind, fresh_grad)
def _plan(job_id: str):
    n = int(job_id[2:])
    k = (n - 1) % 3  # 0 junior, 1 mid, 2 senior
    senior = k == 2
    plan = [(3, "ideal", not senior and k == 0), (3, "ideal", False)]
    plan += [(2, "strong", not senior), (2, "strong", False)]
    if k < 2:
        plan += [(2, "strong", k == 0)]
    plan += [(1, "adjacent", True), (1, "adjacent", False)]
    if senior:
        plan += [(1, "seniority_mismatch", False)]
    hard = {0: ["wrong_stack", "lexical_trap"], 1: ["wrong_stack", "buzzword", "lexical_trap"],
            2: ["wrong_stack", "buzzword"]}[k]
    plan += [(0, h, h == "lexical_trap") for h in hard]
    if k != 1:
        plan.append((0, "easy", True))
    return plan

FILLER = [
    "Collaborated with product managers and designers to scope features and plan releases.",
    "Reviewed teammates' code and wrote clear documentation for new contributors.",
    "Presented progress to stakeholders and gathered feedback after each milestone.",
    "Mentored interns and ran weekly knowledge-sharing sessions.",
    "Investigated production incidents and wrote post-incident summaries.",
    "Improved reliability by tracking errors and following up on root causes.",
    "Balanced delivery speed with maintainability when planning technical work.",
    "Worked with a distributed team across several time zones.",
    "Estimated tasks, broke large problems into small steps, and delivered on time.",
    "Handled customer questions and turned recurring issues into improvements.",
    "Documented design decisions so teammates could continue the work later.",
    "Took ownership of features from first idea to release and follow-up.",
]
EVIDENCE = ["Deployed a production service used by real customers.",
            "Wrote automated tests and set up checks that run on every change.",
            "Released a portfolio project with public documentation."]
FRESH_EVIDENCE = ["Shipped a capstone project and presented a live demo.",
                  "Released a portfolio project with public documentation."]
TRAP_TEXT = ("Experienced with Google Analytics and Google Sheets. Good communication, goal oriented, "
             "always going the extra mile. Rustic design sense and a good eye for detail.")


def _render_skill(rng: random.Random, tax: dict, skill: str) -> str:
    aliases = tax[skill]
    alias = skill if rng.random() < 0.45 and skill in aliases else rng.choice(aliases)
    if alias in FIXED_CASE:
        return FIXED_CASE[alias]
    form = rng.choice(["lower", "title", "upper", "lower"])
    out = {"lower": alias, "title": alias.title(), "upper": alias.upper()}[form]
    return out + (" " if rng.random() < 0.1 else "")


def _job_record(spec) -> dict:
    jid, fam, title, req, pref, core, swap, lo, hi, wrong, adj = spec
    desc = (f"{title}. Build robust, scalable, production-grade {FAMILY_WORD[fam]} used by real customers. "
            "Own features end to end, review code, and improve reliability.")
    return {"job_id": jid, "family": fam, "title": title, "description": desc, "required_skills": req,
            "preferred_skills": pref, "min_years": lo, "max_years": hi, "created_at": "2026-01-01T00:00:00Z"}


def _build_text(rng, spec, years, rendered, evidence, kind, fresh) -> str:
    fam, title = spec[1], spec[2]
    if kind == "buzzword":
        pitch = (f"Results-driven engineer building robust, scalable, production-grade {FAMILY_WORD[fam]} "
                 "used by real customers. Own features end to end, review code, and improve reliability. ")
        return pitch * 2 + f"Looking for a {FAMILY_NAME[fam]} engineering role."
    parts = []
    if fresh:
        parts.append(f"Recent graduate in computer science interested in {FAMILY_NAME[fam]} work.")
    else:
        parts.append(f"{years} years of experience in {FAMILY_NAME[fam]} engineering.")
    if kind == "lexical_trap":
        parts.append(TRAP_TEXT)
    if rendered:
        parts.append("Worked with " + ", ".join(rendered[:3]) + ".")
    if evidence:
        parts.append(rng.choice(FRESH_EVIDENCE if fresh else EVIDENCE))
    n_fill = 0 if fresh else rng.choice([2, 4, 12, 26, 30])
    if fresh and rng.random() < 0.3:
        n_fill = 1
    for i in range(n_fill):
        parts.append(f"In role {i % 5 + 1}: " + FILLER[(i + rng.randrange(12)) % len(FILLER)])
    return " ".join(parts)


def _candidate_skills(rng, spec, label, kind):
    jid, fam, title, req, pref, core, swap, lo, hi, wrong, adj = spec
    noncore = [s for s in req if s not in core]
    if kind == "ideal":
        return list(req) + rng.sample(pref, rng.choice([1, 2])), True
    if kind == "strong":
        dropped = swap[0] if swap else rng.choice(noncore)
        skills = [s for s in req if s != dropped]
        if swap:
            skills.append(swap[1])
        return skills + rng.sample(pref, 1), rng.random() < 0.6
    if kind == "adjacent":
        skills = rng.sample(adj, rng.choice([2, 3]))
        if rng.random() < 0.5:
            skills.append(core[0])
        return skills, False
    if kind == "seniority_mismatch":
        return list(req) + rng.sample(pref, 1), True
    if kind == "wrong_stack":
        return rng.sample(wrong, rng.choice([3, 4]) if len(wrong) > 3 else 3), rng.random() < 0.5
    if kind in ("lexical_trap", "buzzword"):
        return rng.sample(wrong, rng.choice([1, 2])), False
    return rng.sample(EASY_NEG[fam], 3), False  # easy


def _years(rng, spec, kind, fresh) -> int:
    lo, hi = spec[7], spec[8]
    if fresh:
        return 0
    if kind == "seniority_mismatch":
        return rng.choice([0, 1])
    if kind in ("ideal",):
        return rng.randint(max(lo, 1), hi)
    if kind == "strong":
        return rng.randint(max(lo - 1, 1), hi)
    return rng.randint(1, 6)


def generate_golden(seed: int = SEED) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    tax = load_taxonomy()
    jobs, candidates, labels = [], [], []
    n = 0
    for spec in JOBS:
        jobs.append(_job_record(spec))
        for label, kind, fresh in _plan(spec[0]):
            n += 1
            skills, evidence = _candidate_skills(rng, spec, label, kind)
            if fresh and kind in ("ideal", "strong"):
                evidence = True
            years = _years(rng, spec, kind, fresh)
            order = list(skills)
            rng.shuffle(order)
            rendered = [_render_skill(rng, tax, s) for s in order]
            nonc = sum(1 for s, r in zip(order, rendered) if r.strip().lower() != s)
            text = _build_text(rng, spec, years, rendered, evidence, kind, fresh)
            words = len(text.split())
            cid = f"GC{n:03d}"
            candidates.append({"candidate_id": cid, "city": rng.choice(CITIES), "years_exp": years,
                               "raw_skills": rendered, "resume_text": text})
            labels.append({
                "job_id": spec[0], "candidate_id": cid, "label": label, "family": spec[1],
                "split": "holdout" if spec[0] in HOLDOUT else "dev",
                "hard_negative": kind if kind in ("wrong_stack", "lexical_trap", "buzzword") else None,
                "kind": kind, "fresh_grad": years == 0,
                "length": "short" if words < 80 else ("long" if words > 300 else "medium"),
                "alias_heavy": bool(order) and nonc / len(order) >= 0.4,
                "evidence": bool(evidence), "intended_skills": sorted(set(order)),
            })
    return {"jobs": jobs, "candidates": candidates, "labels": labels}


def _write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, ignoring line-ending style (Git on Windows may check out CRLF)."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def write_golden(out_dir: str | Path, seed: int = SEED) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = generate_golden(seed)
    for name in ("jobs", "candidates", "labels"):
        _write(out / f"{name}.jsonl", data[name])
    manifest = {
        "name": "golden_v1", "rubric_version": RUBRIC_VERSION, "seed": seed,
        "pairs": len(data["labels"]), "jobs": len(data["jobs"]),
        "holdout_jobs": sorted(HOLDOUT),
        "sha256": {f: sha256_file(out / f) for f in GOLDEN_FILES},
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(golden_dir: str | Path) -> None:
    d = Path(golden_dir)
    manifest = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        if sha256_file(d / name) != expected:
            raise ValueError(f"golden file changed: {name} (create golden_v2 instead of editing v1)")


def load_golden(golden_dir: str | Path, verify: bool = True) -> dict:
    d = Path(golden_dir)
    if verify:
        verify_manifest(d)
    read = lambda n: [json.loads(x) for x in (d / f"{n}.jsonl").read_text(encoding="utf-8").splitlines()]  # noqa: E731
    return {"jobs": read("jobs"), "candidates": read("candidates"), "labels": read("labels")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/eval/golden_v1")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    print(json.dumps(write_golden(a.out, a.seed), indent=2))


if __name__ == "__main__":
    main()
