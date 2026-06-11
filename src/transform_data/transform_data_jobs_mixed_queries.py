import pandas as pd
import json
import random
import ast
from pathlib import Path
import argparse

# =========================
# CLI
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
# LOAD DATA
# =========================

df = pd.read_csv(CSV_PATH)

if SIZE and SIZE != "full":
    df = df.sample(n=int(SIZE), random_state=42).reset_index(drop=True)

df = df.reset_index(drop=True)

# =========================
# SKILLS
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

        return [s.strip().strip("[]'\"") for s in x.split(",") if s.strip()]

    return []

df["skills_list"] = df["job_skills"].fillna("").apply(parse_skills)
df["skills_list"] = df["skills_list"].apply(lambda s: list({x.lower() for x in s}))

# =========================
# CORPUS
# =========================

with open(OUTPUT_CORPUS, "w", encoding="utf-8") as f:
    for idx, row in df.iterrows():
        doc = {
            "_id": f"job_{idx}",
            "title": row.get("job_title_short", ""),
            "skills_list": row["skills_list"],
            "text": (
                f"Title: {row.get('job_title','')}. "
                f"Location: {row.get('job_location','')}. "
                f"Company: {row.get('company_name','')}. "
                f"Skills: {', '.join(row['skills_list'])}. "
                f"Remote: {row.get('job_work_from_home', False)}. "
                f"Schedule: {row.get('job_schedule_type','')}."
            )
        }
        f.write(json.dumps(doc, ensure_ascii=False) + "\n")

print(f"Corpus: {len(df)} docs")

# =========================
# QUERY TYPES
# =========================

def format_skills(skills):
    if len(skills) == 0:
        return "IT skills"
    if len(skills) == 1:
        return skills[0]
    if len(skills) == 2:
        return f"{skills[0]} {skills[1]}"
    return " ".join(skills[:3])

# -------------------------
# NATURAL LANGUAGE QUERIES
# -------------------------

NL_TEMPLATES = [
    "Ich suche eine Stelle als {role} mit Erfahrung in {skills}.",
    "Gesucht wird ein {role}, der Kenntnisse in {skills} besitzt.",
    "Welche Jobs passen zu jemandem mit {skills}?",
    "Ich interessiere mich für eine Position als {role} mit Fokus auf {skills}.",
    "Ich möchte als {role} arbeiten und habe Erfahrung in {skills}.",
]

# -------------------------
# KEYWORD QUERIES
# -------------------------

KW_TEMPLATES = [
    "{role} {skills}",
    "{skills} {role}",
    "{role} {skills} remote",
    "{skills} job {role}",
    "{role} hiring {skills}",
]

# =========================
# QUERY BUILDER
# =========================

def build_query(row):
    role = row.get("job_title_short", "")

    skills = row["skills_list"]
    if len(skills) > 3:
        skills = random.sample(skills, 3)

    skills_text = format_skills(skills)

    if random.random() < 0.5:
        # NATURAL LANGUAGE
        return random.choice(NL_TEMPLATES).format(
            role=role,
            skills=skills_text
        )
    else:
        # KEYWORD STYLE
        return random.choice(KW_TEMPLATES).format(
            role=role,
            skills=skills_text
        )

# =========================
# QUERY + QRELS
# =========================

queries = {}
qrels = []

for idx, row in df.iterrows():
    qid = f"q{idx}"
    docid = f"job_{idx}"

    queries[qid] = build_query(row)
    qrels.append((qid, docid, 1))

# =========================
# SAVE
# =========================

with open(OUTPUT_QUERIES, "w", encoding="utf-8") as f:
    for qid, text in queries.items():
        f.write(json.dumps({"_id": qid, "text": text}, ensure_ascii=False) + "\n")

with open(OUTPUT_QRELS, "w", encoding="utf-8") as f:
    f.write("query-id\tcorpus-id\tscore\n")
    for qid, docid, score in qrels:
        f.write(f"{qid}\t{docid}\t{score}\n")

print(f"Queries: {len(queries)}")
print(f"Qrels: {len(qrels)}")
print("Done.")