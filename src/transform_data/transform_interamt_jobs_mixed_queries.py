import json
import random
import argparse
from pathlib import Path

# =====================================================
# CLI
# =====================================================

parser = argparse.ArgumentParser()
parser.add_argument("--input",  required=True, help="Pfad zur JSON-Datei (dtag-Format)")
parser.add_argument("--output", required=True, help="Ausgabeverzeichnis (BEIR-Format)")
parser.add_argument("--size",   default=None,  help="Anzahl Stellen (int oder 'full')")
args = parser.parse_args()

INPUT_PATH = Path(args.input)
OUTPUT_DIR = Path(args.output)
SIZE       = args.size

OUTPUT_CORPUS  = OUTPUT_DIR / "corpus.jsonl"
OUTPUT_QUERIES = OUTPUT_DIR / "queries.jsonl"
OUTPUT_QRELS   = OUTPUT_DIR / "qrels" / "test.tsv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "qrels").mkdir(parents=True, exist_ok=True)

random.seed(42)

# =====================================================
# LOAD DATA
# =====================================================

print("Lade Daten...")

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    raw = json.load(f)

records = raw.get("data", [])

if SIZE and SIZE != "full":
    records = random.sample(records, min(int(SIZE), len(records)))

print(f"Stellen geladen: {len(records)}")

# =====================================================
# HELPER: Felder normalisieren
# =====================================================

def get_str(record, key):
    v = record.get(key, "") or ""
    return str(v).strip()

def get_list(record, key):
    v = record.get(key, []) or []
    if isinstance(v, list):
        return [str(x).strip().lower() for x in v if x and str(x).strip()]
    return []

def get_ort(record):
    orte = record.get("einsatzorte", []) or []
    if not orte:
        return "", ""
    first = orte[0] if isinstance(orte[0], dict) else {}
    ort        = str(first.get("ort", "") or "").strip()
    bundesland = str(first.get("bundesland", "") or "").strip()
    return ort, bundesland

def get_dienstverhaeltnis_types(record):
    dv = record.get("dienstverhaeltnise", []) or []
    types = []
    for d in dv:
        if isinstance(d, dict):
            t = d.get("type", "")
            if t:
                types.append(t)
    return types

def get_beschaeftigungsart(record):
    """Lesbarer String für Beschäftigungsart."""
    tv = get_str(record, "teilzeitVollzeit")
    bb = get_str(record, "beschaeftigungsbereich")
    bd = get_str(record, "beschaeftigungsdauer")
    parts = [p for p in [tv, bb, bd] if p]
    return ", ".join(parts)

# =====================================================
# CORPUS
# =====================================================

print("Generiere Corpus...")

# Vorverarbeitung: Index aufbauen
processed = []
for idx, rec in enumerate(records):
    aufgaben   = get_list(rec, "aufgabenbereich")
    fachrichtung = get_str(rec, "fachrichtung").lower()
    ort, bundesland = get_ort(rec)
    bezeichnung = get_str(rec, "stellenbezeichnung")
    beschreibung = get_str(rec, "stellenbeschreibung")
    behoerde    = get_str(rec, "behoerde")
    art         = get_beschaeftigungsart(rec)
    tv          = get_str(rec, "teilzeitVollzeit")

    processed.append({
        "_id": f"job_{idx}",
        "bezeichnung": bezeichnung,
        "fachrichtung": fachrichtung,
        "aufgaben": aufgaben,
        "ort": ort,
        "bundesland": bundesland,
        "behoerde": behoerde,
        "art": art,
        "tv": tv,
        "beschreibung": beschreibung,
    })

with open(OUTPUT_CORPUS, "w", encoding="utf-8") as f:
    for p in processed:
        doc = {
            "_id":  p["_id"],
            "title": p["bezeichnung"],
            "text": (
                f"Stelle: {p['bezeichnung']}. "
                f"Behörde: {p['behoerde']}. "
                f"Fachrichtung: {p['fachrichtung']}. "
                f"Aufgaben: {', '.join(p['aufgaben'])}. "
                f"Ort: {p['ort']}, {p['bundesland']}. "
                f"Beschäftigung: {p['art']}. "
                f"Beschreibung: {p['beschreibung'][:500]}"
            )
        }
        f.write(json.dumps(doc, ensure_ascii=False) + "\n")

print(f"Corpus-Größe: {len(processed)}")

# =====================================================
# QUERY TEMPLATES
# =====================================================

NL_TEMPLATES = [
    "Ich suche eine Stelle als {bezeichnung} im Bereich {fachrichtung}.",
    "Gesucht wird eine Position als {bezeichnung} mit Aufgaben in {aufgaben}.",
    "Welche Stellen gibt es für {fachrichtung} in {ort}?",
    "Ich interessiere mich für eine Tätigkeit als {bezeichnung} bei einer Behörde.",
    "Ich möchte als {bezeichnung} arbeiten und habe Erfahrung im Bereich {fachrichtung}.",
    "Gibt es offene Stellen als {bezeichnung} in {bundesland}?",
    "Ich suche eine {art}-Stelle als {bezeichnung}.",
]

KW_TEMPLATES = [
    "{bezeichnung} {fachrichtung}",
    "{fachrichtung} {ort}",
    "{bezeichnung} {ort}",
    "{bezeichnung} Behörde {fachrichtung}",
    "{fachrichtung} {art}",
    "{bezeichnung} {bundesland}",
]

HYBRID_TEMPLATES = [
    "{bezeichnung} {fachrichtung} {ort}",
    "{fachrichtung} {art} {bundesland}",
    "{bezeichnung} {aufgaben}",
    "{fachrichtung} {ort} {art}",
]

CONSTRAINT_TEMPLATES = [
    "{art} {bezeichnung}",
    "{bezeichnung} in {ort}",
    "{bezeichnung} {bundesland}",
    "{art} {fachrichtung} {bundesland}",
]

# =====================================================
# QUERY GENERATION
# =====================================================

def format_aufgaben(aufgaben):
    if not aufgaben:
        return "allgemeine Verwaltungsaufgaben"
    sample = random.sample(aufgaben, min(2, len(aufgaben)))
    return " und ".join(sample)

def build_query(p):
    bezeichnung = p["bezeichnung"]
    fachrichtung = p["fachrichtung"] or "Verwaltung"
    aufgaben_str = format_aufgaben(p["aufgaben"])
    ort = p["ort"] or "Deutschland"
    bundesland = p["bundesland"] or "Deutschland"
    art = p["art"] or "Vollzeit"

    q_type = random.random()

    if q_type < 0.25:
        tmpl = random.choice(KW_TEMPLATES)
    elif q_type < 0.50:
        tmpl = random.choice(NL_TEMPLATES)
    elif q_type < 0.80:
        tmpl = random.choice(HYBRID_TEMPLATES)
    elif q_type < 0.90:
        tmpl = random.choice(CONSTRAINT_TEMPLATES)
    else:
        # Aufgaben-only
        return aufgaben_str

    query = tmpl.format(
        bezeichnung=bezeichnung,
        fachrichtung=fachrichtung,
        aufgaben=aufgaben_str,
        ort=ort,
        bundesland=bundesland,
        art=art,
    ).strip()

    return query if query else bezeichnung or "Stellensuche"

# =====================================================
# RELEVANZLOGIK
# =====================================================

def relevance(p1, p2):
    """
    3 – Self-match (wird separat gesetzt)
    2 – Gleiche Fachrichtung + ≥2 Aufgaben-Overlap
    1 – Gleiche Fachrichtung ODER ≥1 Aufgaben-Overlap
    0 – Kein Match
    """
    same_fach = (
        p1["fachrichtung"]
        and p2["fachrichtung"]
        and p1["fachrichtung"] == p2["fachrichtung"]
    )
    overlap = len(set(p1["aufgaben"]) & set(p2["aufgaben"]))

    if same_fach and overlap >= 2:
        return 2
    if same_fach or overlap >= 1:
        return 1
    return 0

# =====================================================
# QUERIES + QRELS
# =====================================================

print("Generiere Queries und Qrels...")

TOP_K    = 10
SAMPLE_K = 50  # Vergleich pro Query (O(n) statt O(n²))

queries = {}
qrels   = []

for i, p in enumerate(processed):
    qid   = f"q{i}"
    docid = p["_id"]

    queries[qid] = build_query(p)

    # Self-match
    qrels.append((qid, docid, 3))

    # Sample aus dem Rest
    candidates = random.sample(
        [j for j in range(len(processed)) if j != i],
        min(SAMPLE_K, len(processed) - 1)
    )

    scored = []
    for j in candidates:
        score = relevance(p, processed[j])
        if score > 0:
            scored.append((processed[j]["_id"], score))

    # Top-K
    scored.sort(key=lambda x: x[1], reverse=True)
    for d, s in scored[:TOP_K]:
        qrels.append((qid, d, s))

# =====================================================
# SAVE
# =====================================================

with open(OUTPUT_QUERIES, "w", encoding="utf-8") as f:
    for qid, text in queries.items():
        f.write(json.dumps({"_id": qid, "text": text}, ensure_ascii=False) + "\n")

with open(OUTPUT_QRELS, "w", encoding="utf-8") as f:
    f.write("query-id\tcorpus-id\tscore\n")
    for qid, docid, score in qrels:
        f.write(f"{qid}\t{docid}\t{score}\n")

# =====================================================
# SUMMARY
# =====================================================

avg_qrels = len(qrels) / len(queries) if queries else 0

print(f"\n--- Ergebnis ---")
print(f"Stellen (Corpus):  {len(processed)}")
print(f"Queries:           {len(queries)}")
print(f"Qrels-Einträge:    {len(qrels)}")
print(f"Ø Qrels/Query:     {avg_qrels:.1f}")
print(f"Gespeichert in:    {OUTPUT_DIR}")