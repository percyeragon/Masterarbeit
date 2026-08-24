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
parser.add_argument("--input",  required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--size",   default=None)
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

QUERY_VARIANTS = 4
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

# Mapping der "type"-Discriminator-Werte aus dienstverhaeltnise[] sowie des
# "bewerbungsprozess"-Enums auf lesbare Labels fürs corpus.jsonl -- 1:1
# übernommen aus transform_interamt_jobs_expert_queries.py, damit alle drei
# Datasets dieselben Labels für DocumentDetails im REST-Service liefern.
DIENSTVERHAELTNIS_TYPE_LABELS = {
    "ANGESTELLTER":       "Angestellter",
    "BEAMTER":             "Beamter",
    "DUALES_STUDIUM":      "Duales Studium",
    "PRAKTIKUM":           "Praktikum",
    "BEAMTENANWAERTER":    "Beamtenanwärter",
    "AUSBILDUNG":          "Ausbildung",
    "RUHESTAND":           "Ruhestand",
}

BEWERBUNGSPROZESS_LABELS = {
    "ONLINE": "Online-Bewerbung",
    "ONLINE_URL_BEHOERDE": "Online-Bewerbung über Behörden-Portal",
    "OHNE_SYSTEMUNTERSTUETZUNG": "Ohne Online-System (z.B. E-Mail/Post)",
}


def normalize_dienstverhaeltnisse(items):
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

    # Zusätzliche, rein additive Corpus-Felder für DocumentDetails im
    # REST-Service (siehe build_document_details() dort) -- bisher fehlten
    # diese komplett im Corpus, obwohl der Rohdatensatz sie hat (verglichen
    # mit transform_interamt_jobs_expert_queries.py, das dieselben Felder
    # bereits schreibt).
    dienstverhaeltnis_labels = normalize_dienstverhaeltnisse(rec.get("dienstverhaeltnise"))
    einsatzorte_normalized   = normalize_einsatzorte(rec.get("einsatzorte"))
    behoerde_url             = get_str(rec, "behoerdeUrl") or None
    kennung                  = get_str(rec, "kennung") or None
    veroeffentlicht_am       = get_str(rec, "datumVeroeffentlicht") or get_str(rec, "datumLiveVom") or None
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
# QUERY TEMPLATES
# =====================================================

def pick(lst, n=1):
    if not lst:
        return []
    return random.sample(lst, min(n, len(lst)))

def build_query(p):
    title   = p["title"]
    kws     = p["desc_kws"]
    aufg    = p["aufgaben"]
    ort     = p["ort"]
    bl      = p["bundesland"]
    az      = p["arbeitszeit"]
    bf      = p["befristung"]
    snippet = p["desc_snippet"]
    fach    = p["fachrichtung"]

    # Entferne Keywords die bereits im (gekürzten) Titel stecken
    title_lower = title.lower()
    kws_filtered = [k for k in kws if k.lower() not in title_lower]
    kw_str   = " ".join(pick(kws_filtered, 3))
    aufg_str = " und ".join(pick(aufg, 2)) if aufg else ""
    loc      = ort or bl

    q_type = random.random()

    # ── KEYWORD (25 %) ──────────────────────────────────────────
    if q_type < 0.25:
        options = []
        if title and kw_str:
            options.append(f"{title} {kw_str}")
        if kw_str and loc:
            options.append(f"{kw_str} {loc}")
        if title and loc:
            options.append(f"{title} {loc}")
        if aufg_str and loc:
            options.append(f"{aufg_str} {loc}")
        if title and az:
            options.append(f"{az} {title}")
        if aufg_str and kw_str:
            options.append(f"{aufg_str} {kw_str}")
        query = random.choice(options) if options else kw_str or title

    # ── NATURAL LANGUAGE (25 %) ─────────────────────────────────
    elif q_type < 0.50:
        templates = []
        if title and loc:
            templates.append(f"Ich suche eine Stelle als {title} in {loc}.")
        if aufg_str and loc:
            templates.append(f"Welche Stellen gibt es im Bereich {aufg_str} in {loc}?")
        if title and az and bf:
            templates.append(f"Gibt es eine {az}-Stelle ({bf}) als {title}?")
        if title and az:
            templates.append(f"Gibt es offene {az}-Stellen als {title}?")
        if aufg_str and az:
            templates.append(f"Ich suche eine {az}-Stelle im Bereich {aufg_str}.")
        if fach and loc:
            templates.append(f"Welche Jobs gibt es im Fachbereich {fach} in {loc}?")
        if kw_str and loc:
            templates.append(f"Ich suche eine Stelle mit Schwerpunkt {kw_str} in {loc}.")
        if aufg_str and bl:
            templates.append(f"Ich suche eine Stelle im Bereich {aufg_str} in {bl}.")
        if title:
            templates.append(
                f"Welche Jobs gibt es aktuell als {title}?"
            )

            templates.append(
                f"Ich suche eine Stelle als {title}."
            )

        if aufg_str:
            templates.append(
                f"Welche Stellenangebote passen zu {aufg_str}?"
            )

        if fach:
            templates.append(
                f"Welche Tätigkeiten im Bereich {fach} werden angeboten?"
            )

        if aufg_str:
            templates.append(
                f"Ich habe Erfahrung im Bereich {aufg_str} und suche einen Job."
            )

        if title:
            templates.append(
                f"Welche öffentlichen Arbeitgeber suchen {title}?"
            )
        query = random.choice(templates) if templates else f"Stelle als {title}"

    # ── HYBRID (30 %) ───────────────────────────────────────────
    elif q_type < 0.80:
        options = []
        if title and aufg_str:
            options.append(f"{title} {aufg_str}")
        if kw_str and aufg_str:
            options.append(f"{aufg_str} {kw_str}")
        if title and kw_str and loc:
            options.append(f"{title} {kw_str} {loc}")
        if az and aufg_str and loc:
            options.append(f"{az} {aufg_str} {loc}")
        if kw_str and loc:
            options.append(f"{kw_str} {loc}")
        if title and fach:
            options.append(f"{title} {fach}")
        if aufg_str and kw_str and loc:
            options.append(f"{aufg_str} {kw_str} {loc}")
        query = random.choice(options) if options else f"{title} {kw_str}".strip()

    # ── CONSTRAINT (10 %) ───────────────────────────────────────
    elif q_type < 0.90:
        options = []
        if az and title:
            options.append(f"{az}-Stelle {title}")
        if bf and title:
            options.append(f"{title} {bf}")
        if az and aufg_str and loc:
            options.append(f"{aufg_str} {az} {loc}")
        if bl and aufg_str:
            options.append(f"{aufg_str} {bl}")
        if az and kw_str:
            options.append(f"{az} {kw_str} {loc or bl}")
        query = random.choice(options) if options else f"{az} {title}".strip()

    # ── BESCHREIBUNGS-SNIPPET (10 %) ────────────────────────────
    else:
        query = snippet if snippet else kw_str or title

    query = query.strip()
    if len(query) < 4:
        query = title or "Stelle öffentlicher Dienst"
    return query

# =====================================================
# RELEVANZLOGIK
# =====================================================

def text_similarity(a, b):
    return SequenceMatcher(
        None,
        a.lower(),
        b.lower()
    ).ratio()


def relevance(p1, p2):
    overlap = len(
        set(p1["aufgaben"])
        & set(p2["aufgaben"])
    )

    keyword_overlap = len(
        set(map(str.lower, p1["desc_kws"]))
        & set(map(str.lower, p2["desc_kws"]))
    )

    title_sim = text_similarity(
        p1["title"],
        p2["title"]
    )

    score = 0

    if overlap >= 2:
        score += 2
    elif overlap >= 1:
        score += 1

    if keyword_overlap >= 2:
        score += 1

    if title_sim > 0.6:
        score += 1

    return min(score, 3)

# =====================================================
# QUERIES + QRELS
# =====================================================

print("Generiere Queries und Qrels...")

TOP_K    = 10
SAMPLE_K = 50

queries = {}
qrels   = []
for i, p in enumerate(processed):
    docid = p["_id"]

    for v in range(QUERY_VARIANTS):

        qid = f"q{i}_{v}"

        queries[qid] = build_query(p)

        qrels.append((qid, docid, 3))

        candidates = random.sample(
            [j for j in range(len(processed)) if j != i],
            min(SAMPLE_K, len(processed) - 1)
        )

        scored = []

        for j in candidates:
            score = relevance(
                p,
                processed[j]
            )

            if score > 0:
                scored.append(
                    (
                        processed[j]["_id"],
                        score
                    )
                )

        scored.sort(
            key=lambda x: x[1],
            reverse=True
        )

        for d, s in scored[:TOP_K]:
            qrels.append((qid, d, s))

        negative_candidates = [
            j for j in range(len(processed))
            if j != i and relevance(
                p,
                processed[j]
            ) == 0
        ]

        for neg in random.sample(
            negative_candidates,
            min(
                NEGATIVE_SAMPLES,
                len(negative_candidates)
            )
        ):
            qrels.append(
                (
                    qid,
                    processed[neg]["_id"],
                    0
                )
            )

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

print(f"\n--- Ergebnis ---")
print(f"Stellen (Corpus):  {len(processed)}")
print(f"Queries:           {len(queries)}")
print(f"Qrels-Einträge:    {len(qrels)}")
print(f"Ø Qrels/Query:     {avg_qrels:.1f}")
print(f"Gespeichert in:    {OUTPUT_DIR}")
print(f"\n--- 20 Beispiel-Queries ---")
sample_ids = random.sample(list(queries.keys()), min(20, len(queries)))
for qid in sorted(sample_ids):
    print(f"  {qid}: {queries[qid]}")