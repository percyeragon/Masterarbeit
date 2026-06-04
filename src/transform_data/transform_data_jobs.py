import pandas as pd
import json
import random
from pathlib import Path

CSV_PATH = "data/raw/data_jobs.csv"
OUTPUT_DIR = Path("benchmark_nl")

OUTPUT_QUERIES = OUTPUT_DIR / "queries.jsonl"
OUTPUT_QRELS = OUTPUT_DIR / "qrels" / "test.tsv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "qrels").mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)
df["job_skills"] = df["job_skills"].fillna("")

def parse_skills(x):
    if isinstance(x, list):
        return x
    return [s.strip() for s in str(x).split(",") if s.strip()]

df["skills_list"] = df["job_skills"].apply(parse_skills)

# -----------------------------
# Natural language templates
# -----------------------------
TEMPLATES = [
    "Ich suche einen {role} mit Erfahrung in {skills}.",
    "Gesucht wird ein {role} mit Kenntnissen in {skills}.",
    "Ich interessiere mich für eine Stelle als {role} mit {skills}.",
    "Job als {role}, idealerweise mit {skills}.",
    "Suche {role} Position mit Fokus auf {skills}.",
    "{role} Stelle mit {skills} gesucht.",
]

REMOTE_PREFIX = [
    "Remote",
    "100% remote",
    "Homeoffice",
    "Remote möglich"
]

def build_natural_query(row):
    role = row.get("job_title_short", "Fachkraft")

    skills = row.get("skills_list", [])
    if not skills:
        skills = ["allgemeinen IT-Kenntnissen"]

    skills = random.sample(skills, min(len(skills), 3))
    skills_text = ", ".join(skills)

    template = random.choice(TEMPLATES)
    query = template.format(role=role, skills=skills_text)

    # optional remote injection
    if row.get("job_work_from_home", False):
        if random.random() < 0.6:
            query = random.choice(REMOTE_PREFIX) + " - " + query

    # optional location injection (light realism)
    if pd.notna(row.get("job_location")) and random.random() < 0.3:
        query += f" in {row['job_location']}"

    return query

# -----------------------------
# Build dataset
# -----------------------------
queries = {}
qrels = []

for idx, row in df.iterrows():
    qid = f"q{idx}"
    doc_id = f"job_{idx}"

    queries[qid] = build_natural_query(row)
    qrels.append((qid, doc_id, 1))

# -----------------------------
# Save queries
# -----------------------------
with open(OUTPUT_QUERIES, "w", encoding="utf-8") as f:
    for qid, text in queries.items():
        f.write(json.dumps({
            "_id": qid,
            "text": text
        }) + "\n")

# -----------------------------
# Save qrels (BEIR format)
# -----------------------------
with open(OUTPUT_QRELS, "w", encoding="utf-8") as f:
    f.write("query-id\tcorpus-id\tscore\n")
    for qid, doc_id, score in qrels:
        f.write(f"{qid}\t{doc_id}\t{score}\n")

print("Done: Natural language queries generated")