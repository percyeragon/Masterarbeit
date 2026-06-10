import pandas as pd
import json
import random
import ast
from pathlib import Path
import argparse

# =========================
# CLI CONFIG
# =========================

parser = argparse.ArgumentParser()

parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--size", default=None)

args = parser.parse_args()

CSV_PATH = args.input
OUTPUT_DIR = Path(args.output)
SIZE = args.size

OUTPUT_CORPUS = OUTPUT_DIR / "corpus.jsonl"
OUTPUT_QUERIES = OUTPUT_DIR / "queries.jsonl"
OUTPUT_QRELS = OUTPUT_DIR / "qrels" / "test.tsv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "qrels").mkdir(parents=True, exist_ok=True)

random.seed(42)

# =========================
# LOAD DATA (ONLY ONCE)
# =========================

df = pd.read_csv(CSV_PATH)

# =========================
# SIZE CONTROL
# =========================

if SIZE and SIZE != "full":
    df = df.sample(n=int(SIZE), random_state=42).reset_index(drop=True)

# reset index AFTER sampling (important for stable IDs)
df = df.reset_index(drop=True)

# =========================
# SKILL PARSING
# =========================

def parse_skills(x):
    if pd.isna(x):
        return []

    if isinstance(x, list):
        return x

    if isinstance(x, str):
        try:
            parsed = ast.literal_eval(x)
            if isinstance(parsed, list):
                return [str(s).strip() for s in parsed]
        except:
            pass

        return [
            s.strip().replace("[", "").replace("]", "").replace("'", "").replace('"', "")
            for s in x.split(",")
            if s.strip()
        ]

    return []

df["skills_list"] = df["job_skills"].fillna("").apply(parse_skills)

# normalize skills ONCE
df["skills_list"] = df["skills_list"].apply(
    lambda skills: list({s.strip().lower() for s in skills})
)

# =========================
# CORPUS
# =========================

print("Generating corpus...")

with open(OUTPUT_CORPUS, "w", encoding="utf-8") as f:
    for idx, row in df.iterrows():
        doc = {
            "_id": f"job_{idx}",
            "title": str(row.get("job_title_short", "")),
            "skills_list": row.get("skills_list", []),
            "text": (
                f"Job Title: {row.get('job_title','')}. "
                f"Location: {row.get('job_location','')}. "
                f"Company: {row.get('company_name','')}. "
                f"Required Skills: {', '.join(row['skills_list'])}. "
                f"Remote: {row.get('job_work_from_home', False)}. "
                f"Schedule: {row.get('job_schedule_type','')}."
            ),
        }

        f.write(json.dumps(doc, ensure_ascii=False) + "\n")

print(f"Corpus: {len(df)} docs")

# =========================
# QUERY GENERATION
# =========================

TEMPLATES = [
    "Ich suche eine Stelle als {role} mit Erfahrung in {skills}.",
    "Gesucht wird ein {role}, der Kenntnisse in {skills} besitzt.",
    "Welche Jobs gibt es für jemanden mit Erfahrung in {skills}?",
    "Ich interessiere mich für eine Position als {role} mit Schwerpunkt auf {skills}.",
    "Suche eine {role}-Position, bei der {skills} gefragt sind.",
    "Ich möchte als {role} arbeiten und bringe Erfahrung in {skills} mit.",
    "Welche Stellen passen zu jemandem mit Kenntnissen in {skills}?",
    "Ich suche eine neue Herausforderung als {role} mit Erfahrung in {skills}.",
]

REMOTE_TEXT = [
    "Die Stelle sollte remote möglich sein.",
    "Homeoffice wäre wünschenswert.",
    "Remote-Arbeit wird bevorzugt.",
    "Idealerweise handelt es sich um eine Remote-Stelle."
]

def format_skills(skills):
    if len(skills) == 0:
        return "allgemeinen IT-Technologien"
    if len(skills) == 1:
        return skills[0]
    if len(skills) == 2:
        return f"{skills[0]} und {skills[1]}"
    return ", ".join(skills[:-1]) + " und " + skills[-1]


def build_query(row):
    role = str(row.get("job_title_short", "")).strip()

    skills = row["skills_list"]
    if len(skills) > 3:
        skills = random.sample(skills, 3)

    skills_text = format_skills(skills)

    query = random.choice(TEMPLATES).format(
        role=role,
        skills=skills_text
    )

    if row.get("job_work_from_home", False) and random.random() < 0.5:
        query += " " + random.choice(REMOTE_TEXT)

    return query

# =========================
# QUERY + QRELS
# =========================

print("Generating queries...")

with open(OUTPUT_QUERIES, "w", encoding="utf-8") as qf, \
     open(OUTPUT_QRELS, "w", encoding="utf-8") as rf:

    rf.write("query-id\tcorpus-id\tscore\n")

    for idx, row in df.iterrows():

        qid = f"q{idx}"
        docid = f"job_{idx}"

        qf.write(json.dumps({
            "_id": qid,
            "text": build_query(row)
        }, ensure_ascii=False) + "\n")

        rf.write(f"{qid}\t{docid}\t1\n")

print(f"Queries: {len(df)}")
print(f"Qrels: {len(df)}")
print("Done.")
print(f"Saved to: {OUTPUT_DIR}")