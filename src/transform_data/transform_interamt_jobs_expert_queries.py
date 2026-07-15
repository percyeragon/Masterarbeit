import json
import math
import random
import re
import argparse
import sys
from pathlib import Path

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
# (auf 2 angehoben, da Score 1 vorher schon durch einen einzigen
# zufälligen Keyword-Treffer erreichbar war -> zu viel Rauschen)
MIN_RELEVANCE_SCORE = 2
# Anzahl zufälliger Negativ-Beispiele (Score 0) pro Query
NEGATIVE_SAMPLES = 10

# Verbesserte Schwellwerte für bessere Präzision und Recall
WEIGHTED_OVERLAP_SCORE_2_STRICT = 18.0
WEIGHTED_OVERLAP_SCORE_1_LENIENT = 10.0

# Query-Boilerplate Stopwords (spezifische Floskeln, die in Profil-Queries vorkommen)
QUERY_BOILERPLATE = {
    "profil","anfrage","suche","gesuche","suchen","sucht","job","jobs",
    "stelle","stellen","stellenausschreibung","stellenangebot",
    "interesse","interessiere","interessiert",
    "umkreis","umschwung","km","kilometer","fahrt","minuten",
    "wohnung","wohnort","wohnhaft","wohne","wohnen",
    "bundesland","bundesweit","deutschland","deutschlandweit",
    "kategorie","ort","bereich","bereichs",
    "einstiegsamt","einstellung",
}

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

# Mapping der "type"-Discriminator-Werte aus dienstverhaeltnise[] (siehe
# API-Schema: DienstverhaeltnisAngestellter/-Beamter/-DualesStudium/...)
# auf lesbare, filterbare Labels fürs corpus.jsonl.
DIENSTVERHAELTNIS_TYPE_LABELS = {
    "ANGESTELLTER":       "Angestellter",
    "BEAMTER":             "Beamter",
    "DUALES_STUDIUM":      "Duales Studium",
    "PRAKTIKUM":           "Praktikum",
    "BEAMTENANWAERTER":    "Beamtenanwärter",
    "AUSBILDUNG":          "Ausbildung",
    "RUHESTAND":           "Ruhestand",
}

def map_arbeitszeit(raw):
    """Mappt das top-level Feld 'teilzeitVollzeit' (VOLLZEIT/TEILZEIT/BEIDES_MOEGLICH)."""
    return ARBEITSZEIT_MAP.get(raw, "")


def map_befristung(raw):
    """
    Mappt das top-level Feld 'beschaeftigungsdauer' (UNBEFRISTET/BEFRISTET/
    BEFRISTET_OPTION_UNBEFRISTET/KEINE_ANGABE).

    WICHTIG: Das ist ein EIGENES Feld in der Interamt-API, keine Komma-
    Erweiterung von 'teilzeitVollzeit'. Die alte parse_tv()-Funktion hat
    versucht, die Befristung aus 'teilzeitVollzeit' herauszuparsen --
    dort stehen aber nur VOLLZEIT/TEILZEIT/BEIDES_MOEGLICH-Werte drin, nie
    UNBEFRISTET/BEFRISTET. Dadurch war die Befristung im Corpus (Text wie
    strukturiert) bisher immer leer, unabhängig vom echten Wert im Rohdatensatz.
    """
    return BEFRISTUNG_MAP.get(raw, "")


# Mapping des "bewerbungsprozess"-Enums auf lesbare Labels. Ist reiner
# Verfahrenshinweis (kein Freitext/keine URL, wie zuvor angenommen).
BEWERBUNGSPROZESS_LABELS = {
    "ONLINE": "Online-Bewerbung",
    "ONLINE_URL_BEHOERDE": "Online-Bewerbung über Behörden-Portal",
    "OHNE_SYSTEMUNTERSTUETZUNG": "Ohne Online-System (z.B. E-Mail/Post)",
}


def normalize_dienstverhaeltnisse(items):
    """
    dienstverhaeltnise[] enthält typisierte Objekte (Discriminator-Feld
    "type": ANGESTELLTER/BEAMTER/...). Für Filterung/Anzeige reicht uns
    eine flache Liste lesbarer Labels; die typspezifischen Zusatzfelder
    (Tarif, Entgeltgruppe, Besoldung, Laufbahngruppe, Wochenarbeitszeit,
    Ausbildungsdauer) lassen wir hier bewusst weg, da sie fürs Retrieval/
    Filtern aktuell nicht gebraucht werden.
    """
    labels = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        raw_type = str(item.get("type", "")).strip().upper()
        if not raw_type:
            continue
        label = DIENSTVERHAELTNIS_TYPE_LABELS.get(raw_type, raw_type.replace("_", " ").title())
        if label not in labels:
            labels.append(label)
    return labels


def normalize_einsatzorte(items):
    """
    einsatzorte[] enthält pro Standort Ort/Bundesland/PLZ + bereits
    aufgelöste Koordinaten. Die geben wir strukturiert weiter, damit der
    REST-Service für Umkreissuchen nicht mehr per Ortsname nachgeocoden
    muss (unzuverlässig bei kleinen Orten) sondern die echten Koordinaten
    aus der Quelle nutzen kann.
    """
    result = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        ort = str(item.get("ort", "") or "").strip() or None
        bundesland = str(item.get("bundesland", "") or "").strip() or None
        plz = str(item.get("plz", "") or "").strip() or None
        lat_raw = item.get("latitude")
        lon_raw = item.get("longitude")
        try:
            lat = float(lat_raw) if lat_raw not in (None, "") else None
            lon = float(lon_raw) if lon_raw not in (None, "") else None
        except (TypeError, ValueError):
            lat, lon = None, None
        if ort is None and bundesland is None and plz is None and lat is None and lon is None:
            continue
        result.append({
            "ort": ort,
            "bundesland": bundesland,
            "plz": plz,
            "latitude": lat,
            "longitude": lon,
        })
    return result

# =====================================================
# TEXT-HELPERS
# =====================================================

_HTML_TAG   = re.compile(r"<[^>]+>")
_HTML_ENT   = re.compile(r"&(?:[a-z]+|#\d+);")
_WHITESPACE = re.compile(r"\s+")

# Kurze (<5 Zeichen), aber hochspezifische Fach-/Techbegriffe, die sonst durch
# den Längenfilter in extract_keywords fallen würden. Diese Liste ist nicht
# vollständig — bei Bedarf um weitere häufige Kurzbegriffe aus dem Corpus
# ergänzen (z.B. weitere Programmiersprachen, Zertifizierungen, Systeme).
SHORT_TECH_TERMS = {
    "java", "sap", "php", "sql", "aws", "itil", "html", "css", "erp",
    "crm", "bi", "ki", "hr", "vpn", "abap", "css3", "html5", "ios",
    "c++", "react", "node", "devops", "linux", "docker", "azure", "api",
    "golang", "rust", "scala", "hana", "ssis", "ssas",
}

# Domain-spezifische Keywords für bessere Job-Kategorisierung
DOMAIN_KEYWORDS = {
    "frontend": {"frontend", "ui", "ux", "javascript", "react", "angular", "vue", "typescript", "webentwick"},
    "backend": {"backend", "api", "database", "microservice", "node", "python", "fullstack"},
    "devops": {"devops", "kubernetes", "docker", "ci", "cd", "jenkins", "infrastructure", "cloud"},
    "it_admin": {"systemadministr", "it-admin", "it dienst", "it-dienst", "netzwerk", "sicherheit", "firewall"},
    "design": {"designer", "design", "grafik", "kommunikations", "art director", "visuell", "branding"},
    "admin": {"sachbearbeiter", "verwaltung", "administration", "behörde"},
    "project": {"projekt", "projektmanagement", "koordination", "organisator", "organisierend", "prozess", "prozessorient", "softskills"},
    "handwerk": {"handwerk", "handwerker", "meister", "mechatroniker", "koch", "gärtner", "bauer"},
    "ausbildung": {"ausbildung", "auszubild", "duales studium", "studium", "praktikum", "student"},
}

# Gefährliche Keywords für False-Matches (zu allgemein)
FALSE_MATCH_KEYWORDS = {"gruppe", "projekt", "entwicklung", "mitarbeiter"}

def strip_html(text):
    text = _HTML_TAG.sub(" ", text)
    text = _HTML_ENT.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()

# ── Stoppwortliste: Grundwörter + Behördenfloskeln ohne Inhaltswert ──────────
# (bereinigt: Duplikate entfernt, "Menschen" durch "menschen" ersetzt, da
#  der Vergleich ohnehin immer gegen die Kleinschreibung läuft)
STOPWORDS = {
    # Artikel, Pronomen
    "und","oder","der","die","das","des","dem","den",
    "ein","eine","einer","einen","einem","eines",
    "sie","wir","ihr","uns","sich","ich","mich","mir",
    "ihn","ihm","ihnen","deren","dessen",
    "dieses","diese","diesem","dieser","jene","jener","jenes",
    "welche","welcher","welches","solche","solcher","solches",
    # Präpositionen & Konjunktionen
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
    "wollen","will","wollte",
    "möchten","möchte","möchtest",
    # Häufige Verben in Ausschreibungen ohne semantischen Kern
    "bieten","bietet","suchen","sucht","laden",
    "arbeiten","arbeitet","stehen","steht",
    "freuen","freut","freue","freust",
    "bringen","bringt","bringst",
    "nehmen","nimmt","nimmst",
    # Adverbien & Füllwörter
    "nicht","noch","mehr","sehr","bereits","bitte",
    "hier","dort","nun","jetzt","dabei","dazu",
    "daher","davon","daran","darauf","dafür","darunter",
    "hierzu","hierfür","hierbei","hieran",
    "jedoch","zudem","außerdem","darüber","daneben",
    "insbesondere","beispielsweise","mindestens","höchstens",
    "jeweils","sowohl","entweder","weder","zwar","gerne",
    "zunächst","zuletzt","schließlich","grundsätzlich",
    "immer","stets","regelmäßig","entsprechend",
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
    "dich","euch",
    # Verben die durch Längenfilter rutschen
    "sorgen","umfassen","umfasst",
    "machen","geben","zeigen","nutzen","leiten","bauen",
    "leben","lösen","führen","helfen","halten","legen",
    "liegen","wirken","ziehen","binden","tragen","wissen",
    "spielen","setzen","finden","sehen","gehen","kommen","bleiben",
    "lassen","passen","wählen","prüfen",
    "planen","reden","sagen","denken","starten","teilen",
    # Sehr generische Substantive die in jeder Ausschreibung vorkommen
    "aufgaben","aufgabe","aufgabengebiet","aufgabenbereich",
    "bereich","bereiche","bereichen",
    "team","teams","kollegen","kolleginnen","kolleg",
    "haus","posten",
    "rahmen","umfang","inhalt","inhalte",
    "mensch","menschen","person","personen",
    # URLs & Artefakte
    "www","http","https","html","nbsp","mailto",
}

def extract_keywords(text, n=5):
    """
    Extrahiert die n häufigsten inhaltlichen Wörter.
    Nur Wörter ≥5 Zeichen, keine Stoppwörter, keine Großschreibung-only Tokens
    (Abkürzungen wie "BPFI", "TVöD" werden herausgefiltert).
    Ausnahme: SHORT_TECH_TERMS, eine Allowlist kurzer aber hochspezifischer
    Begriffe (z.B. "Java", "SAP", "SQL"), die sonst am Längenfilter scheitern
    würden, obwohl sie für die Relevanzbewertung entscheidend sein können.
    """
    tokens = re.findall(r"[A-Za-zÄÖÜäöüß]{5,}", text)
    tokens = [t for t in tokens
              if t.lower() not in STOPWORDS
              and not t.isupper()          # Abkürzungen raus
              and not t[0].isdigit()]      # Zahlen raus

    for term in SHORT_TECH_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", text, flags=re.IGNORECASE):
            tokens.append(term)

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
    r"\s*\([mwdxf*/]+\)"
    r"|\s*[mMwW]/[wWmM]/[dDxX]"
    r"|\s*objekt-id[:\s]*\d+"
    r"|\s*az[.:\s]+[\w/-]+"
    r"|\s*kdo\w*"
    r"|\s*initiativbewerbung"
    r"|\s*,\s*\d{5}"
    r"|\s*\(\s*\)"
    r"|\s*in\s+vollzeit.*$"
    r"|\s*,\s*in\s+vollzeit.*$"
    r")",
    flags=re.IGNORECASE
)

_TITLE_TAIL = re.compile(
    r"\s+(und$|bzw\.?$|u\.\s?a\.?$|usw\.?$|etc\.?$|sowie$|oder$|"
    r"für\s+die|für\s+den|für\s+das|als\s+die|als\s+den|"
    r"im\s+bereich|in\s+der|in\s+den|in\s+dem|und\s+die|"
    r"sowie\s+die|mit\s+der|mit\s+den)$",
    flags=re.IGNORECASE
)

def _strip_dangling_tail(title):
    """Wendet _TITLE_TAIL wiederholt an, bis sich nichts mehr ändert.
    Ein einzelner Durchlauf reicht nicht, wenn das Entfernen einer Phrase
    eine weitere dangling Phrase freilegt (z.B. "... für die Kripo und" ->
    erst "und" entfernen, dann wird "für die" am neuen Ende sichtbar)."""
    prev = None
    while prev != title:
        prev = title
        title = _TITLE_TAIL.sub("", title).strip()
        title = re.sub(r"[\s,;:/()\-]+$", "", title).strip()
    return title

def shorten_title(title):
    title = _TITLE_NOISE.sub("", title)
    title = re.sub(r"\[.*?\]", "", title)
    title = re.sub(r"\s{2,}", " ", title).strip()
    title = re.sub(r"[\s,;:/()\-]+$", "", title).strip()
    title = _TITLE_TAIL.sub("", title).strip()
    if len(title) > 55:
        title = title[:55].rsplit(" ", 1)[0].rstrip(",;:/-()").strip()
        title = _strip_dangling_tail(title)
    return title

# =====================================================
# SNIPPET-EXTRAKTION
# =====================================================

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
    Gibt den informativsten Satz aus der Beschreibung zurück.
    Wird aktuell nur zur Qualitätskontrolle im Summary-Print verwendet
    (nicht im Corpus-Text selbst, der nutzt die volle Beschreibung).
    """
    text = strip_html(raw_html)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if 25 < len(s.strip()) < 300]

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
    if len(sent) > max_chars:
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

if not INPUT_PATH.exists():
    sys.exit(f"FEHLER: Input-Datei nicht gefunden: {INPUT_PATH}")
if not QUERIES_PATH.exists():
    sys.exit(f"FEHLER: Queries-Datei nicht gefunden: {QUERIES_PATH}")

try:
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
except json.JSONDecodeError as e:
    sys.exit(f"FEHLER: Input-Datei ist kein gültiges JSON ({INPUT_PATH}): {e}")

records = raw.get("data", [])
if not records:
    sys.exit(f"FEHLER: Keine Stellen im Feld 'data' von {INPUT_PATH} gefunden.")

if SIZE and SIZE != "full":
    try:
        size_int = int(SIZE)
    except ValueError:
        sys.exit(f"FEHLER: --size muss 'full' oder eine Zahl sein, erhalten: {SIZE!r}")
    records = random.sample(records, min(size_int, len(records)))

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
    az           = map_arbeitszeit(get_str(rec, "teilzeitVollzeit"))
    bf           = map_befristung(get_str(rec, "beschaeftigungsdauer"))
    raw_desc     = get_str(rec, "stellenbeschreibung")
    desc_clean   = strip_html(raw_desc)
    desc_snippet = extract_best_snippet(raw_desc)
    desc_kws     = extract_keywords(desc_clean, n=6)

    # Strukturierte Rohfelder direkt aus der Interamt-API-Antwort, die wir
    # 1:1 (normalisiert) mit ins Corpus schreiben, damit der REST-Service
    # darauf filtern kann statt den Freitext parsen zu müssen.
    dienstverhaeltnis_labels = normalize_dienstverhaeltnisse(rec.get("dienstverhaeltnise"))
    einsatzorte_normalized   = normalize_einsatzorte(rec.get("einsatzorte"))
    behoerde_url             = get_str(rec, "behoerdeUrl") or None
    kennung                  = get_str(rec, "kennung") or None
    # datumVeroeffentlicht fehlt bei einigen Datensätzen (z.B. Initiativ-
    # bewerbungen) -- datumLiveVom ist offenbar immer gesetzt und dient
    # als Fallback für "seit wann online".
    veroeffentlicht_am       = get_str(rec, "datumVeroeffentlicht") or get_str(rec, "datumLiveVom") or None
    # Echte Bewerbungsfrist (nicht bei jedem Job vorhanden, z.B. nicht bei
    # Initiativbewerbungen/Dauerausschreibungen ohne festes Enddatum).
    bewerbungsfrist          = get_str(rec, "datumBewerbungsfrist") or None
    bewerbungsprozess_raw    = get_str(rec, "bewerbungsprozess")
    bewerbungsprozess        = BEWERBUNGSPROZESS_LABELS.get(bewerbungsprozess_raw, bewerbungsprozess_raw or None)
    anzahl_posten            = rec.get("anzahlPosten")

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
        "dienstverhaeltnis": dienstverhaeltnis_labels,
        "einsatzorte":       einsatzorte_normalized,
        "behoerde_url":      behoerde_url,
        "kennung":           kennung,
        "veroeffentlicht_am": veroeffentlicht_am,
        "bewerbungsfrist":   bewerbungsfrist,
        "bewerbungsprozess": bewerbungsprozess,
        "anzahl_posten":     anzahl_posten,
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
            text = p["desc_clean"]
            last_dot = text.rfind(".")
            if last_dot > 200:
                text = text[:last_dot + 1]
            parts.append(text)

        # WICHTIG: "text" bleibt inhaltlich unverändert (identisch zur
        # bisherigen Version) -- BM25/Dense-Index und der inkrementelle
        # Embedding-Cache (Content-Hash) bleiben dadurch beim Reload gültig.
        # Die strukturierten Felder unten sind rein additiv.
        f.write(json.dumps({
            "_id":   p["_id"],
            "title": p["raw_title"],
            "text":  " ".join(parts),
            # --- Zusätzliche strukturierte Felder für Filterung/Anzeige ---
            "dienstverhaeltnis":    p["dienstverhaeltnis"] or None,
            "bereich":              p["aufgaben"] or None,
            "fachrichtung":         p["fachrichtung"] or None,
            "beschaeftigungsart":   p["arbeitszeit"] or None,
            "beschaeftigungsdauer": p["befristung"] or None,
            "dienstort":            p["ort"] or None,
            "bundesland":           p["bundesland"] or None,
            "einsatzorte":          p["einsatzorte"] or None,
            "dienststelle":         p["behoerde"] or None,
            "url":                  p["behoerde_url"],
            "kennung":              p["kennung"],
            "veroeffentlicht_am":   p["veroeffentlicht_am"],
            "bewerbungsfrist":      p["bewerbungsfrist"],
            "bewerbungsprozess":    p["bewerbungsprozess"],
            "anzahl_posten":        p["anzahl_posten"],
        }, ensure_ascii=False) + "\n")

print(f"Corpus-Größe: {len(processed)}")

# =====================================================
# QUERIES LADEN (vorgefertigte Datei)
# =====================================================

print("Lade vorgefertigte Queries...")

queries = {}
with open(QUERIES_PATH, "r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, 1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            sys.exit(f"FEHLER: Ungültige JSON-Zeile {line_no} in {QUERIES_PATH}: {e}")
        if "_id" not in rec or "text" not in rec:
            sys.exit(f"FEHLER: Zeile {line_no} in {QUERIES_PATH} fehlt '_id' oder 'text': {rec}")
        queries[rec["_id"]] = rec["text"]

if not queries:
    sys.exit(f"FEHLER: Keine Queries in {QUERIES_PATH} gefunden.")

print(f"Queries geladen: {len(queries)}")

# =====================================================
# QUERY-INDEX (Keywords + Orts-Erkennung pro Query)
# =====================================================

ALL_ORTE = {p["ort"].lower() for p in processed if p["ort"]}
ALL_BUNDESLAENDER = {p["bundesland"].lower() for p in processed if p["bundesland"]}

# Einzelne Wort-Tokens aus Orts-/Bundesland-Namen (z.B. "neuenahr" aus
# "Bad Neuenahr-Ahrweiler"), damit auch Teilbegriffe erkannt werden.
LOCATION_TERMS = set()
for _loc in ALL_ORTE | ALL_BUNDESLAENDER:
    LOCATION_TERMS.add(_loc)
    for _w in re.findall(r"[A-Za-zÄÖÜäöüß]{5,}", _loc):
        LOCATION_TERMS.add(_w.lower())

def _normalize_query_text(text):
    """
    Bereinigt Query-Text von häufigen Boilerplate-Elementen.
    - Entfernt "Profil und Anfrage:" Präfix
    - Entfernt Locations-Boilerplate wie "Umkreis X km"
    - Normalisiert zur Fokussierung auf echte Anforderungen
    """
    # Entfernt Standard-Präfixe
    text = re.sub(
        r"^(?:Profil\s+und\s+Anfrage[:|\-])?\s*",
        "",
        text,
        flags=re.IGNORECASE
    ).strip()
    
    # Entfernt typische Location-Boilerplate
    text = re.sub(
        r"\b(?:Umkreis|Umschwung|im\s+Umkreis|in\s+der\s+Nähe)\s+(?:von|um)\s+\d+\s*km\b",
        "",
        text,
        flags=re.IGNORECASE
    ).strip()
    
    # Entfernt "Wohnort STADT" / "wohnhaft in STADT"
    text = re.sub(
        r"\b(?:Wohnort|wohnhaft|wohne|wohnen)\s+\w+",
        "",
        text,
        flags=re.IGNORECASE
    ).strip()

    # Vereinheitlicht häufige Anfrage-Formen, damit Query und Job-Texte
    # überhaupt auf dieselben Kernbegriffe fallen.
    replacements = {
        r"\bausbildungsstellen?\b": "ausbildung",
        r"\bausbildungsplatz\b": "ausbildung",
        r"\bsoftskills?\b": "softskills",
        r"\bprzessorientiert\b": "prozessorientiert",
        r"\bprojektbasiert\b": "projekt",
        r"\borganisatorisch\b": "organisator",
        r"\bmv\b": "mecklenburg-vorpommern",
    }
    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    
    return text

def extract_query_keywords(text, n=25):
    """
    Extrahiert Keywords aus Query mit zusätzlicher Query-spezifischen Bereinigung.
    """
    normalized = _normalize_query_text(text)
    keywords = extract_keywords(normalized, n=n)
    
    # Entfernt Query-spezifisches Boilerplate aus den Keywords
    filtered = [k for k in keywords if k.lower() not in QUERY_BOILERPLATE]
    
    return filtered if filtered else keywords

def extract_query_locations(text):
    text_lower = text.lower()
    found_orte = {o for o in ALL_ORTE if o and re.search(rf"\b{re.escape(o)}\b", text_lower)}
    found_bl   = {b for b in ALL_BUNDESLAENDER if b and re.search(rf"\b{re.escape(b)}\b", text_lower)}
    if re.search(r"\bmv\b", text_lower):
        found_bl.add("mecklenburg-vorpommern")
    return found_orte, found_bl


def detect_domains(text):
    """
    Ermittelt grobe fachliche Domänen aus Query-/Job-Texten.
    Diese Signale helfen gegen generische Fehlmatches wie Designer-Queries
    auf Brandmeister-Jobs oder IT-Queries auf nicht-technische Ausbildung.
    """
    text_lower = text.lower()
    domains = set()
    for domain, markers in DOMAIN_KEYWORDS.items():
        for marker in markers:
            if re.search(rf"\b{re.escape(marker)}\b", text_lower):
                domains.add(domain)
                break
    return domains

query_index = {}
for qid, text in queries.items():
    kws = extract_query_keywords(text)
    orte, bls = extract_query_locations(text)
    query_index[qid] = {
        "keywords": set(k.lower() for k in kws),
        "orte": orte,
        "bundeslaender": bls,
        "domains": detect_domains(_normalize_query_text(text)),
    }

# =====================================================
# RELEVANZLOGIK: Query (Freitext) ↔ Job (Stelle)
# =====================================================

def job_keyword_weights(p):
    weights = {}

    def add(term, weight):
        term = term.strip().lower()
        if not term or term in STOPWORDS or term in QUERY_BOILERPLATE:
            return
        weights[term] = weights.get(term, 0.0) + weight

    # Titel-Keywords bekommen höheres Gewicht, da sie die Kernaussage sind
    for w in re.findall(r"[A-Za-zÄÖÜäöüß]{5,}", p["title"]):
        if w.lower() not in STOPWORDS and w.lower() not in QUERY_BOILERPLATE:
            add(w, 2.5)
    
    # Aufgabenbereiche haben hohe Signifikanz
    for a in p["aufgaben"]:
        add(a, 2.5)
        for w in re.findall(r"[A-Za-zÄÖÜäöüß]{5,}", a):
            add(w, 1.5)
    
    # Fachrichtung ist sehr spezifisch
    if p["fachrichtung"]:
        add(p["fachrichtung"], 2.5)
        for w in re.findall(r"[A-Za-zÄÖÜäöüß]{5,}", p["fachrichtung"]):
            add(w, 1.5)
    
    # Description Keywords weniger gewichtet (viel generisches Zeug darin)
    for kw in p["desc_kws"]:
        add(kw, 0.8)
    
    return weights

for p in processed:
    p["job_kw_weights"] = job_keyword_weights(p)
    p["job_kw_set"] = set(p["job_kw_weights"].keys())
    p["domains"] = detect_domains(
        " ".join(
            [
                p["raw_title"],
                p["title"],
                p["fachrichtung"],
                p["behoerde"],
                p["desc_clean"],
                " ".join(p["aufgaben"]),
            ]
        )
    )

# ── IDF-Gewichtung: seltene (=inhaltstragende) Wörter zählen mehr als ────────
# generische Wörter, die in fast jeder Stellenausschreibung vorkommen
# (z.B. "Erfahrung", "Kenntnisse"), auch wenn sie nicht in der Stoppwortliste
# stehen. Ohne das reicht ein einziges generisches Wort, um eine Stelle als
# "relevant" zu markieren.
_DOC_FREQ = {}
for p in processed:
    for term in p["job_kw_set"]:
        _DOC_FREQ[term] = _DOC_FREQ.get(term, 0) + 1

_N_DOCS = max(len(processed), 1)

def idf(term):
    """
    Berechnet die Inverse Document Frequency mit Boost für:
    - Tech-Begriffe (SHORT_TECH_TERMS): +0.5
    - Domain-spezifische Keywords: +0.3
    - Seltene Begriffe (low df): höheres Gewicht
    """
    df = _DOC_FREQ.get(term, 0)
    base_idf = math.log((_N_DOCS + 1) / (df + 1)) + 1.0
    
    # Boost für Tech-Begriffe und Domain-Keywords
    boost = 0.0
    if term.lower() in SHORT_TECH_TERMS:
        boost += 0.5
    
    # Check Domain Keywords
    for domain, keywords in DOMAIN_KEYWORDS.items():
        if term.lower() in keywords:
            boost += 0.3
            break
    
    # Penalty für False-Match Keywords
    if term.lower() in FALSE_MATCH_KEYWORDS:
        boost -= 0.4
    
    return base_idf + boost


# Schwellenwerte für die IDF-gewichtete Overlap-Summe. Diese sind heuristisch
# und sollten anhand der tatsächlichen Score-Verteilung im Corpus kalibriert
# werden (z.B. Histogramm von weighted_overlap über alle Query/Job-Paare).
# ERHÖHT von 9.0 und 4.5 für strengere Matching:
# - Score 2: stark übereinstimmend (seltene + häufige wichtige Keywords)
# - Score 1: moderate Übereinstimmung
WEIGHTED_OVERLAP_SCORE_2 = 15.0
WEIGHTED_OVERLAP_SCORE_1 = 8.0


def relevance(qinfo, p):
    """
    Bewertet, wie gut eine Stelle p zu einer Profil-Query qinfo passt.
    Gibt (score, keyword_overlap) zurück:
      - score (0-3): gekappter Relevanzscore für die Qrels-Datei
      - keyword_overlap: roher Overlap-Wert, dient als Tie-Breaker

    VERBESSERT:
    - Tech/Domain Keywords werden stärker gewichtet (IDF-Boosts)
    - False-Match Keywords (zu allgemein) werden bestraft
    - Nur hochwertige Matches bekommen Score 2/3
    - Standort-Bonus nur bei textlicher Relevanz >= 1
    """
    shared = qinfo["keywords"] & p["job_kw_set"]
    keyword_overlap = len(shared)
    weighted_overlap = sum(idf(term) * p["job_kw_weights"].get(term, 1.0) for term in shared)

    # Domänen-Match: stärkt echte thematische Treffer und bremst generische
    # Fehlmatches aus.
    query_domains = qinfo.get("domains", set())
    job_domains = p.get("domains", set())
    shared_domains = query_domains & job_domains
    if query_domains:
        if shared_domains:
            weighted_overlap *= 1.2 + (0.1 * (len(shared_domains) - 1))
        else:
            weighted_overlap *= 0.65

    # Bestrafen von False-Match Keywords (wenn nur diese matchen)
    false_match_count = len(shared & FALSE_MATCH_KEYWORDS)
    if false_match_count > 0:
        weighted_overlap *= 0.75
    if keyword_overlap <= 1 and false_match_count > 0:
        weighted_overlap *= 0.65  # nochmal stärker abwerten, wenn nur generische Keywords matchen
    
    # Standort-Match
    loc_match = bool(qinfo["orte"] & {p["ort"].lower()}) if p["ort"] else False
    bl_match  = bool(qinfo["bundeslaender"] & {p["bundesland"].lower()}) if p["bundesland"] else False
    location_bonus = 1 if (loc_match or bl_match) else 0

    # Scoring mit erhöhten Schwellwerten für bessere Präzision
    if weighted_overlap >= WEIGHTED_OVERLAP_SCORE_2:
        score = 2
    elif weighted_overlap >= WEIGHTED_OVERLAP_SCORE_1:
        score = 1
    else:
        score = 0

    # Wenn eine Query eine klare Domäne hat, aber der Job keine passende Domäne
    # signalisiert, lassen wir ihn nicht in die hohe Relevanz rutschen.
    if query_domains and not shared_domains and score > 0 and keyword_overlap <= 2:
        score = max(score - 1, 0)

    # Standort-Bonus nur bei hoher textlicher Relevanz (score >= 1)
    if score >= 1 and location_bonus > 0:
        score = min(score + location_bonus, 3)

    return score, keyword_overlap

# =====================================================
# QRELS GENERIEREN
# =====================================================

print("Berechne Qrels (Keyword-Heuristik)...")

qrels = []
for qid, qinfo in query_index.items():
    scored = []
    for p in processed:
        score, overlap = relevance(qinfo, p)
        if score >= MIN_RELEVANCE_SCORE:
            scored.append((p["_id"], score, overlap))

    # Wenn die harte Heuristik gar nichts findet, nutzen wir einen weichen
    # Domänen-Fallback. Das ist vor allem für sehr profilartige Anfragen wie
    # q038 sinnvoll, bei denen die eigentliche Relevanz eher aus den Softskills
    # und der Arbeitsweise als aus exakten Keyword-Übereinstimmungen kommt.
    if not scored and qinfo.get("domains"):
        fallback = []
        for p in processed:
            shared_domains = qinfo["domains"] & p.get("domains", set())
            if not shared_domains:
                continue

            shared_keywords = qinfo["keywords"] & p["job_kw_set"]
            keyword_overlap = len(shared_keywords)

            score = 1
            if keyword_overlap >= 2:
                score = 2
            if keyword_overlap >= 4:
                score = 3

            loc_match = bool(qinfo["orte"] & {p["ort"].lower()}) if p["ort"] else False
            bl_match  = bool(qinfo["bundeslaender"] & {p["bundesland"].lower()}) if p["bundesland"] else False
            if loc_match or bl_match:
                score = min(score + 1, 3)

            fallback.append((p["_id"], score, keyword_overlap, len(shared_domains)))

        fallback.sort(key=lambda x: (x[1], x[3], x[2]), reverse=True)
        for docid, score, _overlap, _domain_hits in fallback[:TOP_K_PER_QUERY]:
            scored.append((docid, score, _overlap))

    # Sortierung: primär nach Score, sekundär nach rohem Keyword-Overlap.
    # Vorher wurde bei gleichem Score nur über die Lade-Reihenfolge der
    # Input-Datei entschieden ("Top 15" waren bei Gleichstand zufällig).
    scored.sort(key=lambda x: (x[1], x[2]), reverse=True)

    for docid, score, _overlap in scored[:TOP_K_PER_QUERY]:
        qrels.append((qid, docid, score))

    relevant_ids = {d for d, _, _ in scored}
    
    # Verbesserte Negative-Sampling: Vermeidet zu-ähnliche Jobs, die häufig
    # für mehrere Queries relevant sind (z.B. generische "Ausbildung 2026")
    # Diese würden das Modell verwirren ("warum ist das für q1 positiv, aber
    # für q5 negativ?"). Stattdessen bevorzugen wir echte False-Negatives,
    # die textlich einigermaßen passend wirken, aber nicht relevant sind.
    negative_candidates = [
        p["_id"] for p in processed 
        if p["_id"] not in relevant_ids
    ]
    
    # Gewichte negative Samples: Jobs, die auch seltene Keywords mit der Query
    # teilen, bekommen höhere Priorität als Sampling-Quelle (besseres Training)
    if negative_candidates:
        def similarity_to_query(docid):
            p = next(x for x in processed if x["_id"] == docid)
            shared = len(qinfo["keywords"] & p["job_kw_set"])
            return shared
        
        # Sortiere nach Ähnlichkeit (absteigend), bevorzuge schwach-ähnliche
        sorted_negatives = sorted(
            negative_candidates, 
            key=similarity_to_query, 
            reverse=True
        )
        # Nehme aus den Top-Ähnlichen, aber randomisiere noch etwas
        sample_pool = sorted_negatives[:min(len(sorted_negatives), NEGATIVE_SAMPLES * 5)]
        sampled = random.sample(sample_pool, min(NEGATIVE_SAMPLES, len(sample_pool)))
        
        for neg in sampled:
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
for qid in sorted(queries.keys()):
    top = sorted(
        [(d, s) for q, d, s in qrels if q == qid and s > 0],
        key=lambda x: x[1], reverse=True
    )[:3]
    preview = queries[qid][:80].replace("\n", " ")
    print(f"  {qid} ({preview}...):")
    for docid, score in top:
        job = next(p for p in processed if p["_id"] == docid)
        print(f"      [{score}] {job['title']} ({job['ort'] or job['bundesland']})")