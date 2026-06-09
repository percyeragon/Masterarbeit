import pandas as pd
import json
import random
from pathlib import Path

# =========================
# CONFIG
# =========================
CSV_PATH = "../../data/raw/data_jobs_100.csv"
OUTPUT_DIR = Path("data/processed/jobs_beir_keyword")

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

# fill missing skills safely
df["job_skills"] = df["job_skills"].fillna("")

def parse_skills(x):
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        return [s.strip() for s in x.split(",") if s.strip()]
    return []

df["skills_list"] = df["job_skills"].apply(parse_skills)

# =========================
# 1. CORPUS (BEIR format)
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
        "text": text
    }

with open(OUTPUT_CORPUS, "w", encoding="utf-8") as f:
    for doc_id, doc in corpus.items():
        f.write(json.dumps({
            "_id": doc_id,
            "title": doc["title"],
            "text": doc["text"]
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

    # store query
    queries[query_id] = query_text

    # relevance judgment (ground truth)
    qrels.append((query_id, doc_id, 1))

# save queries
with open(OUTPUT_QUERIES, "w", encoding="utf-8") as f:
    for qid, text in queries.items():
        f.write(json.dumps({
            "_id": qid,
            "text": text
        }) + "\n")

# save qrels (BEIR format TSV)
with open(OUTPUT_QRELS, "w", encoding="utf-8") as f:
    f.write("query-id\tcorpus-id\tscore\n")
    for qid, doc_id, score in qrels:
        f.write(f"{qid}\t{doc_id}\t{score}\n")

print(f"Queries saved: {len(queries)}")
print(f"Qrels saved: {len(qrels)}")