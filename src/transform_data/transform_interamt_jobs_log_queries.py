import argparse
import json
import math
import random
import re
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Pfad zur Interamt-Jobs JSON-Datei (Quelle für den Corpus)")
    parser.add_argument("--queries", required=True, help="Pfad zur Query-Datei im Format {\"_id\":..., \"text\":...}")
    parser.add_argument("--output", required=True, help="Zielordner für corpus.jsonl, queries.jsonl und qrels/test.tsv")
    parser.add_argument("--size", default=None, help="Optionale Begrenzung auf N Stellen")
    parser.add_argument("--top-k", type=int, default=20, help="Maximale Anzahl positiver Qrels pro Query")
    parser.add_argument("--negatives", type=int, default=10, help="Anzahl negativer Samples pro Query")
    parser.add_argument("--min-score", type=int, default=2, choices=[1, 2, 3], help="Mindestscore für Positive")
    return parser.parse_args()


def strip_html(text):
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"&(?:[a-z]+|#\d+);", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_UMKREIS_RE = re.compile(r"Im\s+Umkreis\s+von\s*\d+\s*km\s*um\s+(.+?)\s*\(PLZ", re.IGNORECASE)
# Anführungszeichen können am Rand doppelt auftreten (z.B. '""X""') und der
# Begriff selbst kann eingebettete Anführungszeichen enthalten (z.B. bei
# zitierten Jobtiteln). Terminator ist daher der erste Anführungszeichen-Lauf,
# dem direkt ein Satzende (Punkt/Stringende) folgt – nicht das erste Zeichen.
_TERM_RE = re.compile(r'^["“”]+(.*?)["“”]+(?=\.|\s*$)')


def normalize_text(text):
    """Die Log-Queries sind pseudo-natürlichsprachlich serialisierte Objekte
    (z.B. 'Ich suche nach "X". Beschäftigungsverhältnis: ... Im Umkreis von
    50km um Nürnberg (PLZ ...).'). Wir extrahieren gezielt den Kernbegriff und
    den Ort statt naiv am String-Rand zu schneiden – sonst bleiben verwaiste
    Anführungszeichen und Constraint-Sätze im Query-Text hängen."""
    text = text or ""
    text = re.sub(r"^\s*(ich\s+suche\s+nach|suche\s+nach)\s*", "", text, flags=re.IGNORECASE).strip()

    term_match = _TERM_RE.match(text)
    term = term_match.group(1).strip() if term_match else text.strip(' "“”.,:;')

    location_match = _UMKREIS_RE.search(text)
    location = location_match.group(1).strip() if location_match else ""

    combined = " ".join(p for p in [term, location] if p)
    combined = re.sub(r"\s+", " ", combined)
    return combined.strip(" .,:;")


def tokenize(text):
    tokens = re.findall(r"[a-zäöüß]{2,}", (text or "").lower())
    return [t for t in tokens if t not in STOPWORDS]


def get_str(rec, key):
    value = rec.get(key, "") or ""
    return str(value).strip()


def get_list(rec, key):
    value = rec.get(key, []) or []
    if not isinstance(value, list):
        return []
    return [str(x).strip() for x in value if str(x).strip()]


def get_ort(rec):
    einsatzorte = rec.get("einsatzorte", []) or []
    if not einsatzorte or not isinstance(einsatzorte[0], dict):
        return "", ""
    first = einsatzorte[0]
    ort = str(first.get("ort", "") or "").strip()
    bl = str(first.get("bundesland", "") or "").strip()
    return ort, bl


STOPWORDS = {
    "ich", "suche", "nach", "der", "die", "das", "und", "oder", "mit", "für", "von", "im",
    "in", "am", "zu", "zum", "zur", "auf", "bei", "als", "einer", "eine", "einen", "einem",
    "sowie", "bzw", "oder", "auch", "mehr", "sehr", "dass", "wenn", "sind", "wird", "werden",
    "stelle", "stellen", "job", "jobs", "bewerbung", "bewerber", "profil", "anfrage", "gesucht",
    "sucht", "arbeiten", "arbeits", "team", "bereich",
}
# "verwaltung", "amt", "behörde", "dienst" u.ä. waren früher Stopwords, sind
# aber genau die Begriffe, die eine Query fachlich von einer reinen
# Orts-Query unterscheiden (z.B. "Verwaltung Zwickau" vs. "Zwickau"). Wurden
# sie entfernt, kollabierte die Query auf den Ortsnamen allein und jeder Job
# mit diesem Ort/dieser Ortserwähnung bekam automatisch score=3 – unabhängig
# davon, ob es sich überhaupt um eine Verwaltungsstelle handelte.


def build_job_text(rec):
    title = get_str(rec, "stellenbezeichnung")
    desc = strip_html(get_str(rec, "stellenbeschreibung"))
    fachrichtung = get_str(rec, "fachrichtung")
    aufgaben = ", ".join(get_list(rec, "aufgabenbereich"))
    ort, bl = get_ort(rec)
    ort_str = ", ".join(filter(None, [ort, bl]))

    parts = [title, fachrichtung, aufgaben, ort_str, desc]
    return " ".join([p for p in parts if p]).strip()


def build_idf(processed):
    """Dokumentfrequenz-basierte Gewichte, damit seltene/spezifische Tokens
    (z.B. Fachbegriffe) beim Relevanz-Scoring stärker zählen als generische
    Wörter, die den Stopwort-Filter überlebt haben."""
    doc_freq = {}
    for job in processed:
        for token in set(job["title_tokens"]) | set(job["body_tokens"]):
            doc_freq[token] = doc_freq.get(token, 0) + 1
    n_docs = len(processed)
    return {token: math.log((n_docs + 1) / (freq + 1)) + 1.0 for token, freq in doc_freq.items()}


def score_job(query_tokens, job, idf):
    """Score basiert auf dem IDF-gewichteten Anteil der Query, der im Job
    gefunden wird (Coverage), statt auf absoluten Overlap-Zählungen – so
    werden kurze und lange Queries konsistent bewertet."""
    query_set = set(query_tokens)
    if not query_set:
        return 0, 0.0

    title_set = set(job["title_tokens"])
    job_set = title_set | set(job["body_tokens"])
    matched = query_set & job_set
    if not matched:
        return 0, 0.0

    # Bei Mehrwort-Queries muss die Mehrheit der distinkten Query-Begriffe
    # im Job auftauchen. Ohne dieses Count-Kriterium reicht ein einzelner
    # hochgewichteter Token (z.B. ein Ortsname oder eine generische
    # Bildungsfloskel wie "Masterabschluss"), um die IDF-Coverage-Schwellen
    # unten allein zu erreichen – obwohl der eigentliche fachliche Begriff
    # der Query ("Techniker", "Biologie", ...) gar nicht im Job vorkommt.
    if len(query_set) > 1 and len(matched) / len(query_set) <= 0.5:
        return 0, 0.0

    query_weight = sum(idf.get(t, 1.0) for t in query_set)
    matched_weight = sum(idf.get(t, 1.0) for t in matched)
    coverage = matched_weight / query_weight if query_weight else 0.0

    title_matched = query_set & title_set
    title_coverage = len(title_matched) / len(query_set)

    if coverage >= 0.75 or title_coverage >= 0.6:
        score = 3
    elif coverage >= 0.4 or title_matched:
        score = 2
    else:
        score = 1

    return score, coverage


def main():
    args = parse_args()

    input_path = Path(args.input)
    queries_path = Path(args.queries)
    output_dir = Path(args.output)
    size = args.size

    if not input_path.exists():
        sys.exit(f"FEHLER: Input-Datei nicht gefunden: {input_path}")
    if not queries_path.exists():
        sys.exit(f"FEHLER: Queries-Datei nicht gefunden: {queries_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qrels").mkdir(parents=True, exist_ok=True)

    random.seed(42)

    with open(input_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    records = raw.get("data", [])
    if not records:
        sys.exit(f"FEHLER: Keine Stellen im Feld 'data' gefunden: {input_path}")

    if size and size != "full":
        try:
            size_int = int(size)
        except ValueError:
            sys.exit(f"FEHLER: --size muss 'full' oder eine Zahl sein, erhalten: {size!r}")
        records = random.sample(records, min(size_int, len(records)))

    print(f"Stellen geladen: {len(records)}")

    processed = []
    for idx, rec in enumerate(records):
        title = get_str(rec, "stellenbezeichnung")
        description = strip_html(get_str(rec, "stellenbeschreibung"))
        fachrichtung = get_str(rec, "fachrichtung")
        ort, bl = get_ort(rec)
        text = build_job_text(rec)
        title_tokens = tokenize(title)
        body_tokens = tokenize(f"{title} {description} {fachrichtung} {ort} {bl}")
        processed.append({
            "_id": f"job_{idx}",
            "title": title,
            "text": text,
            "ort": ort,
            "bundesland": bl,
            "title_tokens": title_tokens,
            "body_tokens": body_tokens,
        })

    print("Lade Queries...")
    queries = {}
    with open(queries_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                sys.exit(f"FEHLER: Ungültige JSON-Zeile {line_no} in {queries_path}: {e}")
            if "_id" not in rec or "text" not in rec:
                sys.exit(f"FEHLER: Zeile {line_no} fehlt '_id' oder 'text': {rec}")
            qid = str(rec["_id"])
            clean_text = normalize_text(rec["text"])
            queries[qid] = clean_text

    if not queries:
        sys.exit(f"FEHLER: Keine Queries gefunden in {queries_path}")

    print(f"Queries geladen: {len(queries)}")

    with open(output_dir / "corpus.jsonl", "w", encoding="utf-8") as f:
        for job in processed:
            f.write(json.dumps({
                "_id": job["_id"],
                "title": job["title"],
                "text": job["text"],
                "dienstort": job["ort"] or None,
                "bundesland": job["bundesland"] or None,
            }, ensure_ascii=False) + "\n")

    with open(output_dir / "queries.jsonl", "w", encoding="utf-8") as f:
        for qid, text in queries.items():
            f.write(json.dumps({"_id": qid, "text": text}, ensure_ascii=False) + "\n")

    idf = build_idf(processed)

    qrels = []
    for qid, query_text in queries.items():
        query_tokens = tokenize(query_text)

        scored_all = []
        for job in processed:
            score, coverage = score_job(query_tokens, job, idf)
            if score > 0:
                scored_all.append((job["_id"], score, coverage))

        selected = [x for x in scored_all if x[1] >= args.min_score]

        # Falls keine Treffer über der Schwelle liegen, nehme die Jobs mit der
        # höchsten Coverage als schwache Positive (score 1) statt sie zu verwerfen.
        if not selected and scored_all:
            selected = [(docid, 1, coverage) for docid, _, coverage in scored_all]

        selected.sort(key=lambda x: (x[1], x[2]), reverse=True)
        for docid, score, _ in selected[: args.top_k]:
            qrels.append((qid, docid, score))

        # Negatives dürfen keine Query-Terme mit dem Job teilen, sonst landen
        # False Negatives (nur unter der Schwelle) im Score-0-Sample.
        matched_ids = {docid for docid, _, _ in scored_all}
        neg_pool = [job["_id"] for job in processed if job["_id"] not in matched_ids]
        if neg_pool:
            sampled = random.sample(neg_pool, k=min(args.negatives, len(neg_pool)))
            for docid in sampled:
                qrels.append((qid, docid, 0))

    with open(output_dir / "qrels" / "test.tsv", "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for qid, docid, score in qrels:
            f.write(f"{qid}\t{docid}\t{score}\n")

    print(f"Corpus-Größe: {len(processed)}")
    print(f"Queries (übernommen): {len(queries)}")
    print(f"Qrels-Einträge: {len(qrels)}")
    print(f"Gespeichert in: {output_dir}")


if __name__ == "__main__":
    main()
