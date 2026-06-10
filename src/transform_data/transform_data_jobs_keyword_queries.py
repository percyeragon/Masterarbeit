import pandas as pd
import json
import random
from pathlib import Path
import argparse
import ast


# =========================
# CLI CONFIG
# =========================

parser = argparse.ArgumentParser()

parser.add_argument("--input", required=True, help="Path to raw CSV")
parser.add_argument("--output", required=True, help="Output dataset dir")
parser.add_argument("--size", default=None, help="Limit dataset size (int or 'full')")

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

# =========================
# SIZE CONTROL (IMPORTANT)
# =========================

if SIZE and SIZE != "full":
    SIZE = int(SIZE)
    df = df.sample(n=SIZE, random_state=42).reset_index(drop=True)

# =========================
# PREPROCESS SKILLS
# =========================

df["job_skills"] = df["job_skills"].fillna("")

def parse_skills(x):
    if isinstance(x, list):
        return x

    if isinstance(x, str):
        try:
            # versucht Python-List literal zu parsen
            parsed = ast.literal_eval(x)
            if isinstance(parsed, list):
                return [str(s).strip() for s in parsed]
        except:
            pass

        # fallback: CSV split
        return [s.strip().strip("'\"") for s in x.split(",") if s.strip()]

    return []

df["skills_list"] = df["job_skills"].apply(parse_skills)

# reset index after sampling (IMPORTANT for stable IDs)
df = df.reset_index(drop=True)

# =========================
# 1. CORPUS
# =========================

corpus = {}

for idx, row in df.iterrows():
    doc_id = f"job_{idx}"

    text = f"""
Title: {row.get('job_title', '')}
Short Title: {row.get('job_title_short', '')}
Location: {row.get('job_location', '')}
Company: {row.get('company_name', '')}
Skills: {', '.join(row.get('skills_list', []))}
Remote: {row.get('job_work_from_home', '')}
Schedule: {row.get('job_schedule_type', '')}
""".strip()

    corpus[doc_id] = {
        "title": row.get("job_title_short", ""),
        "text": text,
        "skills_list": row.get("skills_list", [])
    }

with open(OUTPUT_CORPUS, "w", encoding="utf-8") as f:
    for doc_id, doc in corpus.items():
        f.write(json.dumps({
            "_id": doc_id,
            "title": doc["title"],
            "text": doc["text"],
            "skills_list": doc["skills_list"]   # 👈 ADD THIS
        }) + "\n")
print(f"Corpus saved: {len(corpus)} docs")

# =========================
# 2. QUERY GENERATION
# =========================

queries = {}
qrels = []

def build_query(row):
    title = row.get("job_title_short", "")

    skills = row.get("skills_list", [])
    if len(skills) > 3:
        skills = random.sample(skills, 3)

    skill_part = " ".join(skills)
    remote = "remote" if row.get("job_work_from_home", False) else ""

    parts = [title, skill_part, remote]
    return " ".join([p for p in parts if p]).strip()

for idx, row in df.iterrows():
    query_id = f"q{idx}"
    doc_id = f"job_{idx}"

    query_text = build_query(row)

    queries[query_id] = query_text
    qrels.append((query_id, doc_id, 1))

# =========================
# SAVE QUERIES
# =========================

with open(OUTPUT_QUERIES, "w", encoding="utf-8") as f:
    for qid, text in queries.items():
        f.write(json.dumps({
            "_id": qid,
            "text": text
        }) + "\n")

# =========================
# SAVE QRELS
# =========================

with open(OUTPUT_QRELS, "w", encoding="utf-8") as f:
    f.write("query-id\tcorpus-id\tscore\n")
    for qid, doc_id, score in qrels:
        f.write(f"{qid}\t{doc_id}\t{score}\n")

print(f"Queries saved: {len(queries)}")
print(f"Qrels saved: {len(qrels)}")