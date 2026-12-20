"""Seeded synthetic data generator (stdlib only, deterministic).

Usage:
    python -m matcher.data_gen --out data/synthetic --seed 42

Writes candidates.jsonl, jobs.jsonl, applications.jsonl. Two runs with the
same seed produce byte-identical files: we use a private random.Random(seed),
a fixed anchor date (never "now"), sorted JSON keys and "\n" newlines.
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

N_CANDIDATES = 300
N_JOBS = 60
N_APPLICATIONS = 1200
DEFAULT_SEED = 42

# Fixed window: 6 months of timestamps, independent of wall-clock time.
START = datetime(2026, 1, 1, 0, 0, 0)
END = datetime(2026, 6, 30, 23, 59, 59)

CITIES = ["Karachi", "Lahore", "Islamabad", "Rawalpindi", "Peshawar",
          "Quetta", "Faisalabad", "Multan", "Hyderabad", "Remote"]

# canonical skill -> messy aliases seen "in the wild"
SKILLS: dict[str, list[str]] = {
    "Python": ["Python", "python", "python ", "PYTHON", "Python3", "py"],
    "JavaScript": ["JavaScript", "javascript", "JS", "js ", "Javascript"],
    "TypeScript": ["TypeScript", "typescript", "TS", "Typescript "],
    "Node.js": ["Node.js", "NodeJS", "nodejs", "Node JS", "node.js "],
    "React": ["React", "react", "ReactJS", "React.js", "reactjs "],
    "SQL": ["SQL", "sql", "Sql ", "T-SQL"],
    "PostgreSQL": ["PostgreSQL", "postgres", "Postgres", "PostgresSQL", "psql"],
    "Docker": ["Docker", "docker", "docker ", "Dockerfile"],
    "Kubernetes": ["Kubernetes", "k8s", "K8s", "kubernetes "],
    "AWS": ["AWS", "aws", "Amazon Web Services", "aws "],
    "Java": ["Java", "java", "JAVA", "Java "],
    "C++": ["C++", "c++", "cpp", "CPP "],
    "Go": ["Go", "Golang", "golang", "go "],
    "Machine Learning": ["Machine Learning", "machine learning", "ML", "ml ", "Machine-Learning"],
    "scikit-learn": ["scikit-learn", "sklearn", "Scikit-Learn", "scikit learn"],
    "PyTorch": ["PyTorch", "pytorch", "Pytorch ", "torch"],
    "Pandas": ["Pandas", "pandas", "pandas ", "PANDAS"],
    "FastAPI": ["FastAPI", "fastapi", "Fast API", "fast-api"],
    "Django": ["Django", "django", "Django ", "DJANGO"],
    "Git": ["Git", "git", "GIT", "git ", "GitHub"],
    "Linux": ["Linux", "linux", "LINUX", "Linux "],
    "Excel": ["Excel", "excel", "MS Excel", "Microsoft Excel"],
    "Communication": ["Communication", "communication", "communication skills", "Comms"],
    "Project Management": ["Project Management", "project management", "PM ", "Proj. Mgmt"],
}
CANON = sorted(SKILLS)  # sorted => stable order regardless of dict history

TECH_CORE = ["Python", "JavaScript", "TypeScript", "Node.js", "React", "SQL",
             "PostgreSQL", "Docker", "Kubernetes", "AWS", "Java", "C++", "Go",
             "Machine Learning", "scikit-learn", "PyTorch", "Pandas", "FastAPI",
             "Django", "Git", "Linux"]

JOB_TEMPLATES = [
    ("Backend Engineer", ["Python", "SQL", "Git"], ["Docker", "FastAPI", "PostgreSQL", "AWS", "Django"]),
    ("Frontend Engineer", ["JavaScript", "React", "Git"], ["TypeScript", "Node.js"]),
    ("Full Stack Developer", ["JavaScript", "Node.js", "SQL"], ["React", "TypeScript", "Docker", "PostgreSQL"]),
    ("Data Scientist", ["Python", "Machine Learning", "Pandas"], ["scikit-learn", "PyTorch", "SQL"]),
    ("ML Engineer", ["Python", "PyTorch", "Machine Learning"], ["Docker", "AWS", "Kubernetes", "FastAPI"]),
    ("DevOps Engineer", ["Linux", "Docker", "Git"], ["Kubernetes", "AWS", "Python", "Go"]),
    ("Data Analyst", ["SQL", "Excel", "Pandas"], ["Python", "Communication"]),
    ("Java Developer", ["Java", "SQL", "Git"], ["Docker", "PostgreSQL", "AWS"]),
    ("Systems Engineer", ["C++", "Linux", "Git"], ["Go", "Python", "Docker"]),
    ("Engineering Manager", ["Project Management", "Communication"], ["Python", "AWS", "Git"]),
]
SENIORITY = ["Junior", "", "", "Senior", "Lead"]

FIRST_NAMES = ["Ayesha", "Ali", "Hassan", "Fatima", "Usman", "Sana", "Bilal", "Zainab",
               "Omar", "Hira", "Hamza", "Maryam", "Saad", "Noor", "Daniyal", "Iqra"]
LAST_NAMES = ["Khan", "Ahmed", "Siddiqui", "Malik", "Qureshi", "Sheikh", "Raza", "Hussain"]
UNIVERSITIES = ["NED University", "FAST-NUCES", "LUMS", "NUST", "IBA", "UET Lahore", "COMSATS"]
DEGREES = ["BS Computer Science", "BS Software Engineering", "BS Data Science", "BE Electrical Engineering"]


def _messy(rng: random.Random, canonical: str) -> str:
    """Pick a messy surface form of a canonical skill."""
    return rng.choice(SKILLS[canonical])


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _rand_dt(rng: random.Random, lo: datetime, hi: datetime) -> datetime:
    span = int((hi - lo).total_seconds())
    return lo + timedelta(seconds=rng.randint(0, max(span, 0)))


def generate_candidates(rng: random.Random, n: int = N_CANDIDATES) -> list[dict]:
    out = []
    for i in range(n):
        roll = rng.random()
        if roll < 0.20:        # fresh grad: sparse profile
            years = 0
            k = rng.randint(1, 3)
        elif roll < 0.50:      # early career
            years = rng.randint(1, 3)
            k = rng.randint(3, 6)
        else:                  # experienced
            years = rng.randint(4, 15)
            k = rng.randint(5, 10)
        pool = TECH_CORE + ["Excel", "Communication", "Project Management"]
        canon = rng.sample(pool, k)
        raw = [_messy(rng, c) for c in canon]
        if rng.random() < 0.15:  # duplicate with different casing
            raw.append(_messy(rng, rng.choice(canon)))
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        city = rng.choice(CITIES)
        uni, deg = rng.choice(UNIVERSITIES), rng.choice(DEGREES)
        if years == 0:
            text = rng.choice([
                f"{name}. Recent graduate, {deg}, {uni}. Skills: {', '.join(raw)}.",
                f"fresh grad from {uni} looking for first role. know {' / '.join(raw)}",
                f"{deg} student, final year project in {raw[0].strip()}. Based in {city}.",
            ])
        else:
            text = (f"{name} - {years} years of experience based in {city}. "
                    f"Worked with {', '.join(raw[:4])}. {deg}, {uni}. "
                    + rng.choice(["Delivered production systems.", "Led small teams.",
                                  "Strong ownership mindset.", "Open to relocation.", ""])).strip()
        out.append({
            "candidate_id": f"C{i + 1:04d}",
            "city": city,
            "years_exp": years,
            "raw_skills": raw,
            "resume_text": text,
            "_canonical_skills": sorted(canon),  # ground truth for Week 2 evaluation
        })
    return out


def generate_jobs(rng: random.Random, n: int = N_JOBS) -> list[dict]:
    out = []
    last_created = END - timedelta(days=30)  # leave room for applications
    for i in range(n):
        title, req, pref = rng.choice(JOB_TEMPLATES)
        level = rng.choice(SENIORITY)
        req_k = rng.randint(max(2, len(req) - 1), len(req))
        required = sorted(rng.sample(req, min(req_k, len(req))))
        extra = [s for s in rng.sample(TECH_CORE, 2) if s not in required]
        preferred = sorted(set(rng.sample(pref, rng.randint(1, len(pref))) + extra) - set(required))
        out.append({
            "job_id": f"J{i + 1:03d}",
            "title": f"{level} {title}".strip(),
            "required_skills": [_messy(rng, s) if rng.random() < 0.3 else s for s in required],
            "preferred_skills": [_messy(rng, s) if rng.random() < 0.3 else s for s in preferred],
            "created_at": _iso(_rand_dt(rng, START, last_created)),
        })
    return out


def _fit_score(cand: dict, job: dict) -> float:
    canon = set(cand["_canonical_skills"])
    req = _canon_lookup(job["required_skills"])
    pref = _canon_lookup(job["preferred_skills"])
    req_cov = len(req & canon) / len(req) if req else 0.0
    pref_cov = len(pref & canon) / len(pref) if pref else 0.0
    return 0.6 * req_cov + 0.2 * pref_cov + 0.2 * min(cand["years_exp"], 8) / 8


_ALIAS_TO_CANON = {a.strip().lower(): c for c, al in SKILLS.items() for a in al + [c]}


def _canon_lookup(raw: list[str]) -> set[str]:
    return {_ALIAS_TO_CANON[r.strip().lower()] for r in raw if r.strip().lower() in _ALIAS_TO_CANON}


def generate_applications(rng: random.Random, candidates: list[dict], jobs: list[dict],
                          n: int = N_APPLICATIONS) -> list[dict]:
    seen: set[tuple[str, str]] = set()
    rows = []
    while len(rows) < n:
        c, j = rng.choice(candidates), rng.choice(jobs)
        key = (c["candidate_id"], j["job_id"])
        if key in seen:
            continue
        seen.add(key)
        created = datetime.strptime(j["created_at"], "%Y-%m-%dT%H:%M:%SZ")
        applied = _rand_dt(rng, created, min(created + timedelta(days=30), END))
        p = max(0.02, min(0.9, _fit_score(c, j) ** 2 * 0.9 + rng.uniform(-0.05, 0.05)))
        rows.append({
            "candidate_id": c["candidate_id"],
            "job_id": j["job_id"],
            "applied_at": _iso(applied),
            "shortlisted": int(rng.random() < p),
        })
    rows.sort(key=lambda r: (r["applied_at"], r["candidate_id"], r["job_id"]))
    return rows


def generate_all(seed: int = DEFAULT_SEED) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    random.seed(seed)  # also seed the global RNG for anything downstream
    candidates = generate_candidates(rng)
    jobs = generate_jobs(rng)
    apps = generate_applications(rng, candidates, jobs)
    for c in candidates:      # ground-truth helper stays internal to the generator
        c.pop("_canonical_skills", None)
    return {"candidates": candidates, "jobs": jobs, "applications": apps}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")


def write_all(out_dir: str | Path, seed: int = DEFAULT_SEED) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = generate_all(seed)
    paths = {}
    for name, rows in data.items():
        paths[name] = out / f"{name}.jsonl"
        write_jsonl(paths[name], rows)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate seeded synthetic resume-matcher data.")
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    for name, p in write_all(args.out, args.seed).items():
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
