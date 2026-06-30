import json
import random
import re
import argparse
from pathlib import Path
from difflib import SequenceMatcher

# =====================================================
# CLI
# =====================================================

parser = argparse.ArgumentParser()
parser.add_argument("--input",  required=True, help="Pfad zur Interamt-Jobs JSON-Datei (Quelle für den Corpus)")
parser.add_argument("--queries", required=True, help="Pfad zur vorgefertigten queries.jsonl (Format: {\"_id\":..., \"text\":...})")
parser.add_argument("--output", required=True)
parser.add_argument("--size",   default=None)
args = parser.parse_args()

INPUT_PATH   = Path(args.input)
QUERIES_PATH = Path(args.queries)
OUTPUT_DIR   = Path(args.output)
SIZE         = args.size

OUTPUT_CORPUS  = OUTPUT_DIR / "corpus.jsonl"
OUTPUT_QUERIES = OUTPUT_DIR / "queries.jsonl"
OUTPUT_QRELS   = OUTPUT_DIR / "qrels" / "test.tsv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "qrels").mkdir(parents=True, exist_ok=True)

random.seed(42)

# Wie viele relevante Jobs pro Query maximal in die Qrels geschrieben werden
TOP_K_PER_QUERY = 15
# Mindest-Score, ab dem ein Job überhaupt als relevant gilt
MIN_RELEVANCE_SCORE = 1
# Anzahl zufälliger Negativ-Beispiele (Score 0) pro Query
NEGATIVE_SAMPLES = 10

# =====================================================
# MAPPINGS
# =====================================================

ARBEITSZEIT_MAP = {
    "VOLLZEIT":        "Vollzeit",
    "TEILZEIT":        "Teilzeit",
    "BEIDES_MOEGLICH": "Vollzeit oder Teilzeit",
}

BEFRISTUNG_MAP = {
    "UNBEFRISTET":                  "unbefristet",
    "BEFRISTET":                    "befristet",
    "BEFRISTET_OPTION_UNBEFRISTET": "befristet mit Übernahmeoption",
    "KEINE_ANGABE":                 "",
}

def parse_tv(raw):
    if not raw:
        return "", ""
    parts = [p.strip() for p in raw.split(",")]
    az, bf = "", ""
    for p in parts:
        if p in ARBEITSZEIT_MAP:
            az = ARBEITSZEIT_MAP[p]
        elif p in BEFRISTUNG_MAP:
            bf = BEFRISTUNG_MAP[p]
    return az, bf

# =====================================================
# TEXT-HELPERS
# =====================================================

_HTML_TAG   = re.compile(r"<[^>]+>")
_HTML_ENT   = re.compile(r"&(?:[a-z]+|#\d+);")
_WHITESPACE = re.compile(r"\s+")

def strip_html(text):
    text = _HTML_TAG.sub(" ", text)
    text = _HTML_ENT.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()

# ── Stoppwortliste: Grundwörter + Behördenfloskeln ohne Inhaltswert ──────────
STOPWORDS = {
    # Artikel, Pronomen
    "und","oder","der","die","das","des","dem","den",
    "ein","eine","einer","einen","einem","eines",
    "sie","wir","ihr","uns","sich","ich","mich","mir",
    "ihn","ihm","ihnen","deren","dessen",
    "dieses","diese","diesem","dieser","jene","jener","jenes",
    "welche","welcher","welches","solche","solcher","solches",
    # Präpositionen & Konjunktionen
    "fuer","fuer","fuer",
    "für","mit","von","zur","zum","beim","bei","im","ins",
    "in","an","auf","aus","nach","seit","bis","ohne",
    "durch","über","unter","zwischen","gegen","trotz",
    "als","wie","dass","ob","aber","auch","sowie",
    "wenn","dann","weil","damit","obwohl","sofern","soweit",
    "bevor","nachdem","solange","falls","wobei","woraus",
    "worin","wozu","womit","worüber","woran",
    # Hilfs- und Modalverben
    "ist","sind","wird","werden","wurden","wurde","worden",
    "haben","hatte","hatten","hat","sein","waren","war",
    "können","kann","konnte","konnten",
    "sollen","soll","sollte","sollten",
    "müssen","muss","musste","müsste",
    "dürfen","darf","durfte",
    "wollen","will","wollte","wollen",
    "möchten","möchte","möchtest",
    # Häufige Verben in Ausschreibungen ohne semantischen Kern
    "bieten","bietet","suchen","sucht","werden","laden",
    "arbeiten","arbeitet","stehen","steht",
    "freuen","freut","freue","freust",
    "bringen","bringt","bringst",
    "nehmen","nimmt","nimmst",
    # Adverbien & Füllwörter
    "nicht","noch","mehr","sehr","auch","bereits","bitte",
    "hier","dort","nun","jetzt","dann","dabei","dazu",
    "daher","davon","daran","darauf","dafür","darunter",
    "hierzu","hierfür","hierbei","hieran",
    "jedoch","zudem","außerdem","darüber","daneben",
    "insbesondere","beispielsweise","mindestens","höchstens",
    "jeweils","sowohl","entweder","weder","zwar","gerne",
    "zunächst","zuletzt","schließlich","grundsätzlich",
    "bereits","immer","stets","regelmäßig","entsprechend",
    "gemeinsam","aktiv","engagiert","flexibel","teamfähig",
    # Floskeln aus Stellenausschreibungen
    "stelle","stellen","stellenausschreibung","stellenangebot",
    "ausschreibung","bewerbungsfrist","beginn","befristung",
    "nächstmöglichen","nächstmögliche","nächstmöglichem",
    "entsprechende","entsprechenden","entsprechender",
    "vergütung","entgeltgruppe","tarifvertrag","tariflich",
    "mitarbeiterin","mitarbeiter","mitarbeitenden",
    "beschäftigte","beschäftigten","beschäftigung",
    "kennziffer","referenznummer","verfahrensnummer",
    "unbefristet","befristet","vollzeit","teilzeit",
    "einstellung","arbeitsverhältnis","arbeitszeit",
    "unsere","unseren","unserem","unserer","unser",
    "ihre","ihren","ihrem","ihrer",
    "seine","seinen","seinem","seiner",
    "weitere","weiteren","weiterem","weiterer",
    "folgende","folgenden","folgender","folgendem",
    "wesentliche","wesentlichen","wesentlicher",
    "relevante","relevanten","relevanter",
    "alle","allen","allem","aller",
    "beide","beiden","jede","jeden","jedem","jeder","jedes",
    "kein","keine","keinen","keinem","keiner",
    "dich","euch","sich",
    # Verben die durch Längenfilter rutschen
    "sorgen","bieten","suchen","stehen","laden","können","werden","umfassen","umfasst",
    "machen","geben","nehmen","zeigen","nutzen","leiten","bauen",
    "leben","lösen","führen","helfen","haben","halten","legen",
    "liegen","wirken","ziehen","binden","tragen","bringen","wissen",
    "spielen","setzen","finden","sehen","gehen","kommen","bleiben",
    "lassen","halten","passen","wählen","bieten","prüfen","leiten",
    "suchen","planen","reden","sagen","denken","starten","teilen",
    # Sehr generische Substantive die in jeder Ausschreibung vorkommen
    "aufgaben","aufgabe","aufgabengebiet","aufgabenbereich",
    "bereich","bereiche","bereichen",
    "team","teams","kollegen","kolleginnen","kolleg",
    "haus","stelle","stellen","posten",
    "rahmen","umfang","inhalt","inhalte",
    "Menschen","mensch","menschen","person","personen",
    # URLs & Artefakte
    "www","http","https","html","nbsp","mailto",
}

def extract_keywords(text, n=5):
    """
    Extrahiert die n häufigsten inhaltlichen Wörter.
    Nur Wörter ≥5 Zeichen, keine Stoppwörter, keine Großschreibung-only Tokens
    (Abkürzungen wie "BPFI", "TVöD" werden herausgefiltert).
    """
    # Nur Wörter mit Kleinbuchstaben (schließt Abkürzungen und reine Großschreibung aus)
    tokens = re.findall(r"[A-Za-zÄÖÜäöüß]{5,}", text)
    tokens = [t for t in tokens
              if t.lower() not in STOPWORDS
              and not t.isupper()          # Abkürzungen raus
              and not t[0].isdigit()]      # Zahlen raus
    freq = {}
    for t in tokens:
        freq[t.lower()] = freq.get(t.lower(), 0) + 1
    seen = {}
    for t in tokens:
        k = t.lower()
        if k not in seen:
            seen[k] = t
    top = sorted(seen.keys(), key=lambda k: -freq[k])[:n]
    return [seen[k] for k in top]

# =====================================================
# TITEL-KÜRZUNG
# =====================================================

_TITLE_NOISE = re.compile(
    r"(?:"
    r"\s*\([mwdxf*/]+\)"              # (m/w/d), (w-m-d) …
    r"|\s*[mMwW]/[wWmM]/[dDxX]"      # ohne Klammern
    r"|\s*objekt-id[:\s]*\d+"
    r"|\s*az[.:\s]+[\w/-]+"
    r"|\s*kdo\w*"
    r"|\s*initiativbewerbung"
    r"|\s*,\s*\d{5}"                  # PLZ
    r"|\s*\(\s*\)"                    # leere Klammern
    r"|\s*in\s+vollzeit.*$"           # "in Vollzeit, unbefristet" am Ende
    r"|\s*,\s*in\s+vollzeit.*$"
    r")",
    flags=re.IGNORECASE
)

# Dangling-Füllwörter am Titelende nach dem Kürzen
_TITLE_TAIL = re.compile(
    r"\s+(und$|für\s+die|für\s+den|für\s+das|als\s+die|als\s+den|"
    r"im\s+bereich|in\s+der|in\s+den|in\s+dem|und\s+die|"
    r"sowie\s+die|mit\s+der|mit\s+den)$",
    flags=re.IGNORECASE
)

def shorten_title(title):
    title = _TITLE_NOISE.sub("", title)
    title = re.sub(r"\[.*?\]", "", title)           # eckige Klammern
    title = re.sub(r"\s{2,}", " ", title).strip()
    title = re.sub(r"[\s,;:/()\-]+$", "", title).strip()
    # Dangling preposition phrases am Ende
    title = _TITLE_TAIL.sub("", title).strip()
    if len(title) > 55:
        title = title[:55].rsplit(" ", 1)[0].rstrip(",;:/-()").strip()
        title = _TITLE_TAIL.sub("", title).strip()
    return title

# =====================================================
# SNIPPET-EXTRAKTION
# =====================================================

# Sätze, die typische Floskel-Eröffnungen haben → überspringen
_FLOSKEL_PATTERNS = re.compile(
    r"^("
    r"wir\s+(sind|suchen|bieten|freuen|stehen)"
    r"|unser\w*\s+(ziel|angebot|haus|team|unter)"
    r"|(die\s+)?(stadt|gemeinde|landkreis|kreis|amt|behörde|bundesamt|"
    r"landesamt|hochschule|universität|bundesanstalt)\s+\w+\s+(ist|hat|"
    r"sucht|bietet|gehört|liegt|verfügt)"
    r"|trier\s+ist"
    r"|eschborn\s+ist"
    r"|\w+\s+ist\s+(eine|ein|der|die|das)\s+(der|die|das)?\s*(größte|"
    r"kleinste|älteste|moderne|führende|zentrale|wichtige)"
    r"|das\s+\w+institut\s+ist"
    r"|gemeinsam\b"
    r"|mit\s+(rund|ca\.|etwa|über)\s+\d"
    r")",
    flags=re.IGNORECASE
)

def extract_best_snippet(raw_html, max_chars=180):
    """
    Gibt den informativsten Satz aus der Beschreibung zurück –
    idealerweise einen, der Aufgaben oder Qualifikationen beschreibt.
    Überspringt Behördenvorstellungen und Selbstlob-Floskeln.
    """
    text = strip_html(raw_html)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if 25 < len(s.strip()) < 300]

    # Bevorzuge Sätze mit Aufgaben-/Qualifikationssignal
    PRIORITY_WORDS = re.compile(
        r"\b(aufgabe|aufgaben|tätigke|zuständig|verantwort|"
        r"qualifika|voraussetz|anforder|kenntniss|erfahrung|"
        r"abgeschloss|studium\b|ausbildung\b|projektmanage|"
        r"koordinier|betreuung|sachbearbeit|leitung\b|entwicklung)",
        flags=re.IGNORECASE
    )

    priority = [s for s in sentences if PRIORITY_WORDS.search(s)
                and not _FLOSKEL_PATTERNS.match(s)]
    fallback = [s for s in sentences if not _FLOSKEL_PATTERNS.match(s)]

    candidates = priority or fallback or sentences
    if not candidates:
        return ""

    sent = candidates[0]
    # Only truncate if clearly too long; prefer a clean full sentence
    if len(sent) > max_chars:
        # Try to find a natural break point at clause boundary
        clause_break = re.search(r"[,;]\s", sent[:max_chars])
        if clause_break and clause_break.end() > 30:
            sent = sent[:clause_break.start()].strip()
        else:
            sent = sent[:max_chars].rsplit(" ", 1)[0].rstrip(",(;").strip()
    return sent

# =====================================================
# FELDER AUSLESEN
# =====================================================

def get_str(rec, key):
    v = rec.get(key, "") or ""
    return str(v).strip()

def get_list(rec, key):
    v = rec.get(key, []) or []
    return [str(x).strip().lower() for x in v if x and str(x).strip()] if isinstance(v, list) else []

def get_ort(rec):
    orte = rec.get("einsatzorte", []) or []
    if not orte or not isinstance(orte[0], dict):
        return "", ""
    f = orte[0]
    return str(f.get("ort","") or "").strip(), str(f.get("bundesland","") or "").strip()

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
# VORVERARBEITUNG
# =====================================================

processed = []
for idx, rec in enumerate(records):
    raw_title    = get_str(rec, "stellenbezeichnung")
    short_title  = shorten_title(raw_title)
    aufgaben     = get_list(rec, "aufgabenbereich")
    fachrichtung = get_str(rec, "fachrichtung").lower()
    ort, bl      = get_ort(rec)
    behoerde     = get_str(rec, "behoerde")
    az, bf       = parse_tv(get_str(rec, "teilzeitVollzeit"))
    raw_desc     = get_str(rec, "stellenbeschreibung")
    desc_clean   = strip_html(raw_desc)
    desc_snippet = extract_best_snippet(raw_desc)
    desc_kws     = extract_keywords(desc_clean, n=6)

    processed.append({
        "_id":          f"job_{idx}",
        "raw_title":    raw_title,
        "title":        short_title,
        "aufgaben":     aufgaben,
        "fachrichtung": fachrichtung,
        "ort":          ort,
        "bundesland":   bl,
        "behoerde":     behoerde,
        "arbeitszeit":  az,
        "befristung":   bf,
        "desc_clean":   desc_clean,
        "desc_snippet": desc_snippet,
        "desc_kws":     desc_kws,
    })

# =====================================================
# CORPUS
# =====================================================

print("Generiere Corpus...")

with open(OUTPUT_CORPUS, "w", encoding="utf-8") as f:
    for p in processed:
        aufgaben_str = ", ".join(p["aufgaben"]) if p["aufgaben"] else ""
        ort_str      = ", ".join(filter(None, [p["ort"], p["bundesland"]]))
        art_str      = ", ".join(filter(None, [p["arbeitszeit"], p["befristung"]]))

        parts = [f"Stelle: {p['raw_title']}."]
        if p["behoerde"]:
            parts.append(f"Behörde: {p['behoerde']}.")
        if p["fachrichtung"]:
            parts.append(f"Fachrichtung: {p['fachrichtung']}.")
        if aufgaben_str:
            parts.append(f"Aufgabenbereich: {aufgaben_str}.")
        if ort_str:
            parts.append(f"Einsatzort: {ort_str}.")
        if art_str:
            parts.append(f"Beschäftigung: {art_str}.")
        if p["desc_clean"]:
            text = p["desc_clean"][:1000]

            last_dot = text.rfind(".")

            if last_dot > 200:
                text = text[:last_dot + 1]

            parts.append(text)

        f.write(json.dumps({
            "_id":   p["_id"],
            "title": p["raw_title"],
            "text":  " ".join(parts),
        }, ensure_ascii=False) + "\n")

print(f"Corpus-Größe: {len(processed)}")

# =====================================================

# =====================================================
# QUERIES LADEN (vorgefertigte Datei)
# =====================================================

print("Lade vorgefertigte Queries...")

queries = {}
with open(QUERIES_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        queries[rec["_id"]] = rec["text"]

print(f"Queries geladen: {len(queries)}")

# =====================================================
# QUERY-INDEX (Keywords + Orts-Erkennung pro Query)
# =====================================================

# Alle bekannten Orte/Bundesländer aus dem Corpus, um sie im Query-Freitext
# wiederzufinden (Freitext nennt z.B. "in Hamburg" oder "im Umkreis Rostock").
ALL_ORTE = {p["ort"].lower() for p in processed if p["ort"]}
ALL_BUNDESLAENDER = {p["bundesland"].lower() for p in processed if p["bundesland"]}

def extract_query_keywords(text, n=25):
    """Gleiche Stoppwort-/Längenlogik wie bei den Stellenbeschreibungen,
    aber mit mehr erlaubten Treffern, da Profil-Queries sehr lang sind."""
    return extract_keywords(text, n=n)

def extract_query_locations(text):
    """Findet im Freitext erwähnte Orte/Bundesländer aus dem Corpus."""
    text_lower = text.lower()
    found_orte = {o for o in ALL_ORTE if o and re.search(rf"\b{re.escape(o)}\b", text_lower)}
    found_bl   = {b for b in ALL_BUNDESLAENDER if b and re.search(rf"\b{re.escape(b)}\b", text_lower)}
    return found_orte, found_bl

query_index = {}
for qid, text in queries.items():
    kws = extract_query_keywords(text)
    orte, bls = extract_query_locations(text)
    query_index[qid] = {
        "keywords": set(k.lower() for k in kws),
        "orte": orte,
        "bundeslaender": bls,
    }

# =====================================================
# RELEVANZLOGIK: Query (Freitext) ↔ Job (Stelle)
# =====================================================

def job_keyword_set(p):
    """Alle inhaltlichen Schlagwörter einer Stelle: Titel, Aufgabenbereich,
    Fachrichtung und Beschreibungs-Keywords, jeweils kleingeschrieben und
    in Einzelwörter zerlegt."""
    words = set()
    for kw in p["desc_kws"]:
        words.add(kw.lower())
    for a in p["aufgaben"]:
        words.add(a.lower())
        for w in re.findall(r"[A-Za-zÄÖÜäöüß]{5,}", a):
            words.add(w.lower())
    for w in re.findall(r"[A-Za-zÄÖÜäöüß]{5,}", p["title"]):
        if w.lower() not in STOPWORDS:
            words.add(w.lower())
    if p["fachrichtung"]:
        words.add(p["fachrichtung"].lower())
        for w in re.findall(r"[A-Za-zÄÖÜäöüß]{5,}", p["fachrichtung"]):
            words.add(w.lower())
    return words


# Job-Keyword-Sets einmal vorab berechnen (Performance)
for p in processed:
    p["job_kw_set"] = job_keyword_set(p)


def relevance(qinfo, p):
    """Bewertet, wie gut eine Stelle p zu einer Profil-Query qinfo passt.
    Score 0-3, rein heuristisch über Wort-Overlap und Ortsbezug."""
    keyword_overlap = len(qinfo["keywords"] & p["job_kw_set"])

    loc_match = bool(qinfo["orte"] & {p["ort"].lower()}) if p["ort"] else False
    bl_match  = bool(qinfo["bundeslaender"] & {p["bundesland"].lower()}) if p["bundesland"] else False

    score = 0
    if keyword_overlap >= 6:
        score += 2
    elif keyword_overlap >= 3:
        score += 1

    if keyword_overlap >= 1:
        score += 1

    if loc_match:
        score += 1
    elif bl_match:
        score += 1

    return min(score, 3)

# =====================================================
# QRELS GENERIEREN
# =====================================================

print("Berechne Qrels (Keyword-Heuristik)...")

qrels = []
for qid, qinfo in query_index.items():
    scored = []
    for p in processed:
        score = relevance(qinfo, p)
        if score >= MIN_RELEVANCE_SCORE:
            scored.append((p["_id"], score))

    scored.sort(key=lambda x: x[1], reverse=True)

    for docid, score in scored[:TOP_K_PER_QUERY]:
        qrels.append((qid, docid, score))

    relevant_ids = {d for d, _ in scored}
    negative_candidates = [p["_id"] for p in processed if p["_id"] not in relevant_ids]

    for neg in random.sample(negative_candidates, min(NEGATIVE_SAMPLES, len(negative_candidates))):
        qrels.append((qid, neg, 0))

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
# SUMMARY + BEISPIELE
# =====================================================

avg_qrels = len(qrels) / len(queries) if queries else 0
queries_without_hits = [qid for qid in queries if not any(q == qid and s > 0 for q, _, s in qrels)]

print(f"\n--- Ergebnis ---")
print(f"Stellen (Corpus):       {len(processed)}")
print(f"Queries (übernommen):   {len(queries)}")
print(f"Qrels-Einträge:         {len(qrels)}")
print(f"Ø Qrels/Query:          {avg_qrels:.1f}")
print(f"Queries ohne Treffer:   {len(queries_without_hits)}")
if queries_without_hits:
    print(f"  -> IDs: {', '.join(sorted(queries_without_hits))}")
print(f"Gespeichert in:         {OUTPUT_DIR}")

print(f"\n--- Beispiel: Top-Treffer für die ersten 5 Queries ---")
for qid in sorted(queries.keys())[:5]:
    top = sorted(
        [(d, s) for q, d, s in qrels if q == qid and s > 0],
        key=lambda x: x[1], reverse=True
    )[:3]
    preview = queries[qid][:80].replace("\n", " ")
    print(f"  {qid} ({preview}...):")
    for docid, score in top:
        job = next(p for p in processed if p["_id"] == docid)
        print(f"      [{score}] {job['title']} ({job['ort'] or job['bundesland']})")