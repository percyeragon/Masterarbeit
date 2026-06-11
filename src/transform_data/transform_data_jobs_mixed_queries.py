import pandas as pd
import json
import random
import ast
from pathlib import Path
import argparse

# =====================================================
# CLI
# =====================================================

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

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv(CSV_PATH)

if SIZE and SIZE != "full":
    df = df.sample(n=int(SIZE), random_state=42).reset_index(drop=True)

df = df.reset_index(drop=True)

# =====================================================
# SKILL PARSING
# =====================================================

def parse_skills(x):
    if pd.isna(x):
        return []

    if isinstance(x, list):
        return x

    if isinstance(x, str):
        try:
            parsed = ast.literal_eval(x)
            if isinstance(parsed, list):
                return [str(s).strip().lower() for s in parsed]
        except:
            pass

        return [
            s.strip().replace("[", "")
                     .replace("]", "")
                     .replace("'", "")
                     .replace('"', "")
                     .lower()
            for s in x.split(",")
            if s.strip()
        ]

    return []

df["skills_list"] = df["job_skills"].fillna("").apply(parse_skills)
df["skills_list"] = df["skills_list"].apply(lambda x: list(set(x)))

# =====================================================
# CORPUS
# =====================================================

print("Generating corpus...")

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

print(f"Corpus size: {len(df)}")

# =====================================================
# QUERY TEMPLATES
# =====================================================

NL_TEMPLATES = [
    "Ich suche eine Stelle als {role} mit Erfahrung in {skills}.",
    "Gesucht wird ein {role} mit Kenntnissen in {skills}.",
    "Welche Jobs passen zu jemandem mit {skills}?",
    "Ich interessiere mich für eine Position als {role} mit Fokus auf {skills}.",
    "Ich möchte als {role} arbeiten und bringe Erfahrung in {skills} mit."
]

KW_TEMPLATES = [
    "{role} {skills}",
    "{skills} {role}",
    "{role} {skills} remote",
    "{skills} job {role}",
    "{role} hiring {skills}"
]

HYBRID_TEMPLATES = [
    "{role} {skills}",
    "remote {role} {skills}",
    "{skills} {role}",
    "{role} {skills} {location}"
]

CONSTRAINT_TEMPLATES = [
    "remote {role}",
    "{role} {location}",
    "{schedule} {role}",
    "{role} in {location}"
]

# =====================================================
# SKILL + RELEVANCE LOGIC
# =====================================================

def skill_overlap(a, b):
    return len(set(a).intersection(set(b)))

def relevance_score(overlap, is_same_doc):
    if is_same_doc:
        return 3
    if overlap >= 4:
        return 2
    if overlap >= 1:
        return 1
    return 0

# =====================================================
# QUERY HELPERS
# =====================================================

def format_skills(skills):
    if len(skills) == 0:
        return "IT skills"
    if len(skills) == 1:
        return skills[0]
    if len(skills) == 2:
        return f"{skills[0]} und {skills[1]}"
    return ", ".join(skills[:3])

def sample_role(role):
    return role

# =====================================================
# QUERY GENERATION
# =====================================================
def safe_join(parts):
    parts = [p.strip() for p in parts if p and str(p).strip()]
    return " ".join(parts).strip()


def build_query(row):

    role = str(row.get("job_title_short", "")).strip()
    skills = row["skills_list"]

    # Skill dropout (safe)
    if len(skills) > 0:
        skills = random.sample(
            skills,
            random.randint(1, min(4, len(skills)))
        )

    location = str(row.get("job_location", "")).strip()
    schedule = str(row.get("job_schedule_type", "")).strip()

    query_type = random.random()

    # -------------------------
    # KEYWORD
    # -------------------------
    if query_type < 0.25:
        query = random.choice(KW_TEMPLATES).format(
            role=role,
            skills=format_skills(skills)
        )

    # -------------------------
    # NATURAL
    # -------------------------
    elif query_type < 0.50:
        query = random.choice(NL_TEMPLATES).format(
            role=role,
            skills=format_skills(skills)
        )

    # -------------------------
    # HYBRID
    # -------------------------
    elif query_type < 0.80:
        query = random.choice(HYBRID_TEMPLATES).format(
            role=role,
            skills=format_skills(skills),
            location=location
        )

    # -------------------------
    # CONSTRAINT
    # -------------------------
    elif query_type < 0.90:
        query = random.choice(CONSTRAINT_TEMPLATES).format(
            role=role,
            location=location,
            schedule=schedule
        )

    # -------------------------
    # SKILLS ONLY
    # -------------------------
    else:
        query = " ".join(skills)

    # FINAL SAFETY LAYER
    query = query.strip()

    if len(query) == 0:
        query = role or "job search"

    return query
# =====================================================
# QRELS (MULTI + GRADED)
# =====================================================
print("Generating queries + qrels...")

queries = {}
qrels = []

TOP_K = 10  # wichtig für Stability

for idx, row in df.iterrows():

    qid = f"q{idx}"
    docid = f"job_{idx}"

    queries[qid] = build_query(row)

    target_skills = set(row["skills_list"])

    # -------------------------
    # 1. SELF MATCH (max relevance)
    # -------------------------
    qrels.append((qid, docid, 3))

    scored_docs = []

    # -------------------------
    # 2. ONLY SAMPLE subset (CRITICAL FIX)
    # -------------------------
    sample_indices = random.sample(
        list(df.index),
        min(len(df), 50)   # statt O(n²)
    )

    for idx2 in sample_indices:

        if idx2 == idx:
            continue

        row2 = df.iloc[idx2]

        overlap = skill_overlap(
            target_skills,
            row2["skills_list"]
        )

        # graded relevance
        if overlap >= 4:
            score = 2
        elif overlap >= 2:
            score = 1
        else:
            continue

        scored_docs.append((f"job_{idx2}", score))

    # -------------------------
    # 3. TOP-K ONLY (VERY IMPORTANT)
    # -------------------------
    scored_docs = sorted(
        scored_docs,
        key=lambda x: x[1],
        reverse=True
    )[:TOP_K]

    qrels.extend([(qid, d, s) for d, s in scored_docs])

# =====================================================
# SAVE QUERIES
# =====================================================

with open(OUTPUT_QUERIES, "w", encoding="utf-8") as f:
    for qid, text in queries.items():
        f.write(json.dumps({
            "_id": qid,
            "text": text
        }, ensure_ascii=False) + "\n")

# =====================================================
# SAVE QRELS
# =====================================================

with open(OUTPUT_QRELS, "w", encoding="utf-8") as f:

    f.write("query-id\tcorpus-id\tscore\n")

    for qid, docid, score in qrels:
        f.write(f"{qid}\t{docid}\t{score}\n")

# =====================================================
# SUMMARY
# =====================================================

print(f"Queries: {len(queries)}")
print(f"Qrels entries: {len(qrels)}")
print("Done.")
print(f"Saved to: {OUTPUT_DIR}")