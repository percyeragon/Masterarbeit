import argparse
import json
import math
import random
import re
import sys
from math import atan2, cos, radians, sin, sqrt
from pathlib import Path

try:
    import pgeocode
    _NOMINATIM = pgeocode.Nominatim("de")
except ImportError:
    _NOMINATIM = None

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

try:
    from nltk.stem.snowball import SnowballStemmer
    _STEMMER = SnowballStemmer("german")
except ImportError:
    _STEMMER = None
    print(
        "WARNUNG: nltk nicht installiert - Matching läuft ohne Stemming "
        "(z.B. 'soziologisch' matcht dann NICHT auf 'Soziologe'). "
        "Für Stemming: pip install nltk --break-system-packages",
        file=sys.stderr,
    )


def progress(iterable, total=None, desc=""):
    """Fortschrittsanzeige für die grossen Verarbeitungsschleifen (Corpus-
    Aufbau, Qrels-Berechnung über alle Queries). Nutzt tqdm falls verfügbar
    (Balken + ETA), sonst einen simplen Fallback, der alle 5% eine Zeile auf
    stderr ausgibt - damit läuft das Skript auch ohne die Extra-Abhängigkeit."""
    if tqdm is not None:
        yield from tqdm(iterable, total=total, desc=desc, unit="it")
        return

    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            total = None

    step = max(1, (total // 20)) if total else None
    for i, item in enumerate(iterable, 1):
        yield item
        if total and (i % step == 0 or i == total):
            pct = 100 * i / total
            print(f"  {desc}: {i}/{total} ({pct:.0f}%)", file=sys.stderr)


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
    """Tokenisiert und stemmt mit dem deutschen Snowball-Stemmer (rein
    Suffix-basiert, keine echte Lemmatisierung). Grund: reines Exact-Match
    verpasst Wortform-Varianten wie 'soziologisch' (Query) vs. 'Soziologe'
    (Job) komplett - das Snowball-Stemming faengt einen Teil dieser Faelle
    ab (siehe Beispiele oben in der Analyse), aber nicht alle (z.B. Ablaut
    wie 'Leitung'/'leiten' oder Komposita wie 'Architekt'/'Architektur'
    bleiben ungematcht, dafuer braeuchte es einen echten Lemmatizer).
    Ohne installiertes nltk faellt die Funktion auf reines Exact-Match
    zurueck (siehe _STEMMER-Fallback oben)."""
    tokens = re.findall(r"[a-zäöüß]{2,}", (text or "").lower())
    tokens = [t for t in tokens if t not in STOPWORDS]
    if _STEMMER is not None:
        tokens = [_STEMMER.stem(t) for t in tokens]
    return tokens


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


# Mappings/Normalisierer für die zusätzlichen, rein additiven Corpus-Felder
# (siehe transform_interamt_jobs_expert_queries.py, von dort 1:1 übernommen,
# damit beide Datasets dieselben lesbaren Labels für DocumentDetails im
# REST-Service liefern). Beeinflussen NICHT die Qrel-Scoring-Constraints
# oben (get_job_constraints/check_metadata_constraints) - die bleiben auf den
# rohen Enum-Werten, damit sich die bestehenden Qrels nicht ändern.
ARBEITSZEIT_MAP = {
    "VOLLZEIT": "Vollzeit",
    "TEILZEIT": "Teilzeit",
    "BEIDES_MOEGLICH": "Vollzeit oder Teilzeit",
}

BEFRISTUNG_MAP = {
    "UNBEFRISTET": "unbefristet",
    "BEFRISTET": "befristet",
    "BEFRISTET_OPTION_UNBEFRISTET": "befristet mit Übernahmeoption",
    "KEINE_ANGABE": "",
}

DIENSTVERHAELTNIS_TYPE_LABELS = {
    "ANGESTELLTER": "Angestellter",
    "BEAMTER": "Beamter",
    "DUALES_STUDIUM": "Duales Studium",
    "PRAKTIKUM": "Praktikum",
    "BEAMTENANWAERTER": "Beamtenanwärter",
    "AUSBILDUNG": "Ausbildung",
    "RUHESTAND": "Ruhestand",
}

BEWERBUNGSPROZESS_LABELS = {
    "ONLINE": "Online-Bewerbung",
    "ONLINE_URL_BEHOERDE": "Online-Bewerbung über Behörden-Portal",
    "OHNE_SYSTEMUNTERSTUETZUNG": "Ohne Online-System (z.B. E-Mail/Post)",
}


def map_arbeitszeit(raw):
    return ARBEITSZEIT_MAP.get(raw, "")


def map_befristung(raw):
    return BEFRISTUNG_MAP.get(raw, "")


def normalize_dienstverhaeltnisse(items):
    """dienstverhaeltnise[] (bzw. der abweichend benannte 'dienstverhaeltnisse'-
    Key, siehe get_job_constraints oben) enthält typisierte Objekte -- für
    Anzeige/Filterung reicht eine flache Liste lesbarer Labels."""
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
    """einsatzorte[] strukturiert (Ort/Bundesland/PLZ/Koordinaten) weitergeben,
    statt nur den ersten Eintrag flach zu übernehmen (siehe get_ort)."""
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


def _first_present(rec, *keys):
    """Gibt den Wert des ersten vorhandenen, nicht-leeren Keys zurück.
    Für Felder, deren genauer Name im rohen Interamt-JSON unsicher ist,
    probieren wir mehrere Kandidaten-Namen durch (siehe FIELD_COVERAGE-Report
    am Skriptende, der zeigt, welcher Kandidat tatsächlich trifft)."""
    for k in keys:
        if k in rec and rec[k] not in (None, "", []):
            return rec[k]
    return None


# Vokabular-Mismatch: die Interamt-Suche verwendet für 'dienstverhaeltnisse'
# ein anderes Enum als die Jobs für 'dienstverhaeltnise[].type' (verifiziert
# anhand von output_v1.json: Job-Typen sind ANGESTELLTER/BEAMTER/
# BEAMTENANWAERTER/AUSZUBILDENDER/PRAKTIKUM/DUALES_STUDIUM/RUHESTAND, aber
# die Suchparameter kennen nur ARBEITNEHMER/BEAMTER/RUHESTAND/
# AUSBILDUNGPRAKTIKUMDUALES_STUDIUM). Ohne dieses Mapping würde ein
# hartes ARBEITNEHMER == ANGESTELLTER? nie matchen und sämtliche
# Angestellten-Jobs bei jeder Anfrage mit employment_type=ARBEITNEHMER
# fälschlich ausschließen.
EMPLOYMENT_TYPE_MAP = {
    "ARBEITNEHMER": {"ANGESTELLTER"},
    "BEAMTER": {"BEAMTER"},
    "RUHESTAND": {"RUHESTAND"},
    "AUSBILDUNGPRAKTIKUMDUALES_STUDIUM": {"AUSZUBILDENDER", "PRAKTIKUM", "DUALES_STUDIUM", "BEAMTENANWAERTER"},
}

# Job-seitig ist laufbahngruppe freier Text (siehe output_v1.json), die
# Query-Metadaten nutzen ein festes Enum. Normalisierung über Teilstring-
# Regeln; Werte wie "Gruppen W"/"Gruppen AW"/bare "2./3./4. Einstiegsamt"
# (ohne "der X. Laufbahngruppe"-Zusatz) kommen im Enum nicht vor und bleiben
# absichtlich ungemappt (kein Fehler, sondern eine reale Lücke im Enum).
_LAUFBAHNGRUPPE_RULES = [
    (re.compile(r"1\.\s*einstiegsamt.*1\.\s*laufbahngruppe", re.IGNORECASE), "ERSTES_EINSTIEGSAMT_ERSTE_LAUFBAHNGRUPPE"),
    (re.compile(r"2\.\s*einstiegsamt.*1\.\s*laufbahngruppe", re.IGNORECASE), "ZWEITES_EINSTIEGSAMT_ERSTE_LAUFBAHNGRUPPE"),
    (re.compile(r"1\.\s*einstiegsamt.*2\.\s*laufbahngruppe", re.IGNORECASE), "ERSTES_EINSTIEGSAMT_ZWEITE_LAUFBAHNGRUPPE"),
    (re.compile(r"2\.\s*einstiegsamt.*2\.\s*laufbahngruppe", re.IGNORECASE), "ZWEITES_EINSTIEGSAMT_ZWEITE_LAUFBAHNGRUPPE"),
    (re.compile(r"laufbahngruppe\s*1\b|laufbahngruppe\s*eins", re.IGNORECASE), "LAUFBAHNGRUPPE_EINS"),
    (re.compile(r"laufbahngruppe\s*2\b|laufbahngruppe\s*zwei", re.IGNORECASE), "LAUFBAHNGRUPPE_ZWEI"),
    (re.compile(r"1\.\s*qualifikationsebene", re.IGNORECASE), "ERSTE_QUALIFIKATIONS_EBENE"),
    (re.compile(r"2\.\s*qualifikationsebene", re.IGNORECASE), "ZWEITE_QUALIFIKATIONS_EBENE"),
    (re.compile(r"3\.\s*qualifikationsebene", re.IGNORECASE), "DRITTE_QUALIFIKATIONS_EBENE"),
    (re.compile(r"4\.\s*qualifikationsebene", re.IGNORECASE), "VIERTE_QUALIFIKATIONS_EBENE"),
    (re.compile(r"gruppe(n)?\s*a\b.*(übergreifend|uebergreifend)", re.IGNORECASE), "GRUPPE_A_UEBERGREIFEND"),
    (re.compile(r"gruppe(n)?\s*b\b", re.IGNORECASE), "GRUPPEN_B"),
    (re.compile(r"einfacher\s*dienst", re.IGNORECASE), "EINFACHER_DIENST"),
    (re.compile(r"mittlerer\s*dienst", re.IGNORECASE), "MITTLERER_DIENST"),
    (re.compile(r"gehobener\s*dienst", re.IGNORECASE), "GEHOBENER_DIENST"),
    (re.compile(r"höherer\s*dienst|hoeherer\s*dienst", re.IGNORECASE), "HOEHERER_DIENST"),
]


def normalize_laufbahngruppe(text):
    """Bildet job-seitigen Freitext (z.B. 'gehobener Dienst BaWü',
    '2. Einstiegsamt (der 2. Laufbahngruppe)') auf den Enum-Wert der
    Query-Metadaten ab, oder None bei unbekannten Varianten."""
    if not text:
        return None
    for pattern, enum_value in _LAUFBAHNGRUPPE_RULES:
        if pattern.search(text):
            return enum_value
    return None


def besoldung_rank(code):
    """Extrahiert die Zahl aus einem Besoldungscode ('A13H' -> 13) für
    Bereichsvergleiche. Der Buchstaben-Suffix (H = Hauptamt o.ä.) wird für
    den Vergleich ignoriert, da er keine strikte Ordnung zur Basis-Stufe hat."""
    if not code:
        return None
    m = re.search(r"(\d+)", str(code))
    return int(m.group(1)) if m else None


def get_job_constraints(rec):
    """Extrahiert die Job-seitigen Felder, die den strukturierten
    Metadaten aus den Log-Queries entsprechen. Feldpfade wurden anhand von
    output_v1.json (echter Interamt-Job-Export) verifiziert:
    - dienstverhaeltnise[].type (nicht 'dienstverhaeltnisse')
    - dienstverhaeltnise[].laufbahngruppe / besoldungVon / besoldungBis
      (verschachtelt, nicht top-level!)
    - beschaeftigungsdauer, teilzeitVollzeit: top-level, wie erwartet
    - datumVeroeffentlicht: top-level (nicht 'veroeffentlichtAm'/-'ungsdatum')
    - einsatzorte[0].latitude/longitude (nicht 'breitengrad'/'laengengrad')

    Bekannte Datenlücke: es gibt KEIN Feld für die Arbeitsform/Homeoffice
    (HYBRID/HOME_OFFICE/VOR_ORT) im Job-Export - das 'workplace'-Metadatum
    aus den Queries kann daher nie gematcht werden."""
    dv_list = rec.get("dienstverhaeltnise") or rec.get("dienstverhaeltnisse") or []
    dv_types = set()
    laufbahngruppen_raw = set()
    besoldung_von, besoldung_bis = [], []
    if isinstance(dv_list, list):
        for dv in dv_list:
            if not isinstance(dv, dict):
                continue
            if dv.get("type"):
                dv_types.add(str(dv["type"]).strip().upper())
            if dv.get("laufbahngruppe"):
                laufbahngruppen_raw.add(str(dv["laufbahngruppe"]).strip())
            von_rank = besoldung_rank(dv.get("besoldungVon"))
            bis_rank = besoldung_rank(dv.get("besoldungBis"))
            if von_rank is not None or bis_rank is not None:
                besoldung_von.append(von_rank if von_rank is not None else bis_rank)
                besoldung_bis.append(bis_rank if bis_rank is not None else von_rank)

    laufbahngruppen = {normalize_laufbahngruppe(t) for t in laufbahngruppen_raw}
    laufbahngruppen.discard(None)

    teilzeit = _first_present(rec, "teilzeitVollzeit", "arbeitszeit", "teilzeit")
    teilzeit = str(teilzeit).strip().upper() if teilzeit else None

    dauer = _first_present(rec, "beschaeftigungsdauer")
    dauer = str(dauer).strip().upper() if dauer else None

    # Arbeitsform/Homeoffice: es gibt kein entsprechendes Feld im Job-Export
    # (siehe Docstring) - bleibt bewusst leer statt weiter zu raten.
    workplace = None

    veroeff = _first_present(rec, "datumVeroeffentlicht", "veroeffentlichtAm", "datumVeroeffentlichung")

    lat = lon = None
    einsatzorte = rec.get("einsatzorte") or []
    if einsatzorte and isinstance(einsatzorte[0], dict):
        first = einsatzorte[0]
        lat_raw = _first_present(first, "latitude", "breitengrad", "lat")
        lon_raw = _first_present(first, "longitude", "laengengrad", "lon")
        try:
            lat = float(lat_raw) if lat_raw is not None else None
            lon = float(lon_raw) if lon_raw is not None else None
        except (TypeError, ValueError):
            lat, lon = None, None

    return {
        "dienstverhaeltnis_types": dv_types,
        "teilzeit": teilzeit,
        "beschaeftigungsdauer": dauer,
        "laufbahngruppe": laufbahngruppen,
        "besoldung_von": besoldung_von,
        "besoldung_bis": besoldung_bis,
        "workplace": workplace,
        "veroeffentlicht_am": veroeff,
        "lat": lat,
        "lon": lon,
    }


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * r * atan2(sqrt(a), sqrt(1 - a))


_PLZ_LATLON_CACHE = {}


def plz_to_latlon(plz):
    """Geokodiert die Herkunfts-PLZ einer Suche (nicht die Jobs selbst -
    das sind bei ~1000 distinkten PLZ aus den Log-Queries wenige Lookups,
    anders als die frühere zu langsame Job-Geokodierung per pgeocode)."""
    if not plz:
        return None, None
    if plz in _PLZ_LATLON_CACHE:
        return _PLZ_LATLON_CACHE[plz]
    result = (None, None)
    if _NOMINATIM is not None:
        row = _NOMINATIM.query_postal_code(plz)
        lat, lon = row.latitude, row.longitude
        if lat == lat and lon == lon:  # NaN-Check
            result = (lat, lon)
    _PLZ_LATLON_CACHE[plz] = result
    return result


WORK_TIME_COMPATIBLE = {
    "VOLLZEIT": {"VOLLZEIT", "BEIDES_MOEGLICH"},
    "TEILZEIT": {"TEILZEIT", "BEIDES_MOEGLICH"},
    "BEIDES_MOEGLICH": {"VOLLZEIT", "TEILZEIT", "BEIDES_MOEGLICH"},
}


def check_metadata_constraints(metadata, constraints):
    """Prüft die strukturierten Query-Metadaten gegen die Job-seitigen
    Constraint-Felder. Gibt (hard_violation, soft_bonus) zurück.

    HARTE Filter (score wird auf 0 gesetzt) nur für Felder, bei denen Query-
    und Job-Seite (ggf. über eine explizite Mapping-Tabelle) dasselbe
    Vokabular abdecken und verifiziert wurden: dienstverhaeltnisse (über
    EMPLOYMENT_TYPE_MAP, da Job-Seite ANGESTELLTER/... statt ARBEITNEHMER/...
    nutzt), beschaeftigungsdauer, teilzeit, published_since. Alles andere
    (Laufbahngruppe, Besoldung, Fachrichtung/specialization, Geo-Radius)
    fließt nur als weicher Bonus ein."""
    if not metadata:
        return False, 0.0

    soft_bonus = 0.0

    employment_type = metadata.get("employment_type")
    if employment_type and constraints["dienstverhaeltnis_types"]:
        wanted_job_types = set()
        for p in str(employment_type).split("|"):
            wanted_job_types |= EMPLOYMENT_TYPE_MAP.get(p.strip().upper(), {p.strip().upper()})
        if wanted_job_types and not (wanted_job_types & constraints["dienstverhaeltnis_types"]):
            return True, 0.0

    contract_duration = metadata.get("contract_duration")
    if contract_duration and constraints["beschaeftigungsdauer"]:
        wanted = str(contract_duration).strip().upper()
        # Nur bei eindeutigem Gegensatz hart ausschließen; "befristet mit
        # Übernahmeoption" ist für beide Seiten ein Grenzfall.
        if {wanted, constraints["beschaeftigungsdauer"]} == {"UNBEFRISTET", "BEFRISTET"}:
            return True, 0.0

    work_time = metadata.get("work_time")
    if work_time and constraints["teilzeit"]:
        compatible = WORK_TIME_COMPATIBLE.get(work_time, {work_time})
        if constraints["teilzeit"] not in compatible:
            return True, 0.0

    # Jobs, die vor dem "veröffentlicht seit"-Datum der Suche live gingen,
    # wären in der echten Suche nie erschienen. '2000-01-01' ist der
    # Default-Wert des Filters (= kein Filter aktiv), siehe
    # extract_queries_from_log.py's build_text().
    published_since = metadata.get("published_since")
    if published_since and published_since != "2000-01-01" and constraints["veroeffentlicht_am"]:
        if constraints["veroeffentlicht_am"] < published_since:
            return True, 0.0

    career_group = metadata.get("career_group")
    if career_group and constraints["laufbahngruppe"]:
        if career_group.strip().upper() in constraints["laufbahngruppe"]:
            soft_bonus += 0.5

    for key in ("salary_min", "salary_max"):
        wanted_rank = besoldung_rank(metadata.get(key))
        if wanted_rank is not None and constraints["besoldung_von"]:
            # weicher Bonus, wenn die gewünschte Stufe in die Spanne
            # irgendeines Dienstverhältnisses des Jobs fällt
            for von, bis in zip(constraints["besoldung_von"], constraints["besoldung_bis"]):
                lo, hi = (von, bis) if von <= bis else (bis, von)
                if lo <= wanted_rank <= hi:
                    soft_bonus += 0.3
                    break

    workplace = metadata.get("workplace")
    if workplace and constraints["workplace"]:
        wanted = {p.strip().upper() for p in str(workplace).split("|") if p.strip()}
        if constraints["workplace"] in wanted:
            soft_bonus += 0.3

    specialization = metadata.get("specialization")
    if specialization:
        wanted_terms = {
            p.strip().lower() for p in re.split(r"[|_]", specialization)
            if len(p.strip()) > 2 and p.strip().lower() not in STOPWORDS
        }
        job_text = f"{constraints.get('fachrichtung_text', '')}".lower()
        if wanted_terms and job_text and any(t in job_text for t in wanted_terms):
            soft_bonus += 0.3

    plz = metadata.get("postal_code")
    radius_str = metadata.get("radius")
    if plz and radius_str and constraints["lat"] is not None and constraints["lon"] is not None:
        try:
            radius_km = float(str(radius_str).rstrip("km"))
        except ValueError:
            radius_km = None
        if radius_km is not None:
            qlat, qlon = plz_to_latlon(plz)
            if qlat is not None:
                dist = haversine_km(qlat, qlon, constraints["lat"], constraints["lon"])
                if dist <= radius_km:
                    soft_bonus += 0.5

    return False, soft_bonus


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


# Ein Treffer im Titel ist deutlich stärkere Evidenz für Relevanz als ein
# Treffer, der nur im Freitext (Beschreibung/Fachrichtung/Aufgabenbereich)
# auftaucht - dort reicht oft generisches Boilerplate ("Digitalisierung, KI,
# Nachhaltigkeit ...") aus, um einen Query-Term zu matchen, ohne dass die
# Stelle inhaltlich etwas damit zu tun hat. Frueher wurde title_tokens als
# Teilmenge von body_tokens behandelt, sodass ein Ein-Wort-Treffer irgendwo
# im Freitext die IDF-Coverage automatisch auf 1.0 trieb (matched ==
# query_set) und selbst bei Ein-Wort-Queries wie "KI"/"Leitung" score=3
# erzeugte, unabhaengig vom Kontext.
FIELD_WEIGHTS = {
    "title": 1.0,
    "body": 0.35,
}


def score_job(query_tokens, job, idf, metadata=None):
    """Score basiert auf dem IDF-gewichteten, nach Titel/Freitext
    gewichteten Anteil der Query, der im Job gefunden wird (Coverage),
    statt auf absoluten Overlap-Zählungen – so werden kurze und lange
    Queries konsistent bewertet, und ein reiner Freitext-Treffer kann
    coverage=1.0 nicht mehr im Alleingang erreichen.

    Wenn `metadata` übergeben wird (strukturierte Felder aus dem neuen
    Query-Format, z.B. employment_type/contract_duration/work_time/PLZ+
    Radius), wird der Text-Score zusätzlich gegen diese Constraints geprüft:
    ein harter Widerspruch (z.B. Query verlangt befristet, Job ist
    unbefristet) setzt den Score auf 0, ein weiches Match (Ort im Radius,
    passende Laufbahngruppe/Arbeitsform/Fachrichtung) hebt den Score um bis
    zu einen Punkt an."""
    query_set = set(query_tokens)
    if not query_set:
        return 0, 0.0

    title_set = set(job["title_tokens"])
    # body_tokens enthält den Titel bereits mit (siehe build_job_text), daher
    # hier explizit die Freitext-only-Menge bilden statt title_set als
    # Teilmenge zu behandeln - sonst würde jeder Titel-Treffer doppelt und
    # jeder Freitext-Treffer mit dem vollen Titel-Gewicht gezählt.
    body_only_set = set(job["body_tokens"]) - title_set

    matched_title = query_set & title_set
    matched_body = query_set & body_only_set
    matched = matched_title | matched_body
    if not matched:
        return 0, 0.0

    # Bei Mehrwort-Queries muss die Mehrheit der distinkten Query-Begriffe
    # im Job auftauchen (unabhängig davon, wo). Ohne dieses Count-Kriterium
    # reicht ein einzelner hochgewichteter Token (z.B. ein Ortsname oder
    # eine generische Bildungsfloskel wie "Masterabschluss"), um die
    # Coverage-Schwellen unten allein zu erreichen – obwohl der eigentliche
    # fachliche Begriff der Query ("Techniker", "Biologie", ...) gar nicht
    # im Job vorkommt.
    if len(query_set) > 1 and len(matched) / len(query_set) <= 0.5:
        return 0, 0.0

    query_weight = sum(idf.get(t, 1.0) for t in query_set)
    if query_weight <= 0:
        return 0, 0.0

    weighted_matched = (
        FIELD_WEIGHTS["title"] * sum(idf.get(t, 1.0) for t in matched_title)
        + FIELD_WEIGHTS["body"] * sum(idf.get(t, 1.0) for t in matched_body)
    )
    coverage = weighted_matched / query_weight

    if coverage >= 0.75:
        score = 3
    elif coverage >= 0.4:
        score = 2
    else:
        score = 1

    if metadata is not None:
        hard_violation, soft_bonus = check_metadata_constraints(metadata, job["constraints"])
        if hard_violation:
            return 0, 0.0
        if soft_bonus >= 0.5:
            score = min(3, score + 1)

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
    field_coverage = {
        "dienstverhaeltnis_types": 0, "teilzeit": 0, "beschaeftigungsdauer": 0,
        "laufbahngruppe (normalisiert)": 0, "besoldung": 0, "veroeffentlicht_am": 0, "lat_lon": 0,
    }
    for idx, rec in progress(list(enumerate(records)), total=len(records), desc="Corpus aufbauen"):
        title = get_str(rec, "stellenbezeichnung")
        description = strip_html(get_str(rec, "stellenbeschreibung"))
        fachrichtung = get_str(rec, "fachrichtung")
        aufgaben = ", ".join(get_list(rec, "aufgabenbereich"))
        ort, bl = get_ort(rec)
        text = build_job_text(rec)
        title_tokens = tokenize(title)
        body_tokens = tokenize(f"{title} {description} {fachrichtung} {ort} {bl}")

        constraints = get_job_constraints(rec)
        constraints["fachrichtung_text"] = f"{fachrichtung} {aufgaben}"

        # Zusätzliche, rein additive Corpus-Felder für DocumentDetails im
        # REST-Service (siehe build_document_details() dort) -- bisher fehlten
        # diese komplett im Corpus, obwohl der Rohdatensatz sie hat (verglichen
        # mit transform_interamt_jobs_expert_queries.py, das dieselben Felder
        # bereits schreibt).
        dienstverhaeltnis_labels = normalize_dienstverhaeltnisse(
            rec.get("dienstverhaeltnise") or rec.get("dienstverhaeltnisse")
        )
        einsatzorte_normalized = normalize_einsatzorte(rec.get("einsatzorte"))
        behoerde = get_str(rec, "behoerde") or None
        behoerde_url = get_str(rec, "behoerdeUrl") or None
        kennung = get_str(rec, "kennung") or None
        veroeffentlicht_am_display = get_str(rec, "datumVeroeffentlicht") or get_str(rec, "datumLiveVom") or None
        bewerbungsfrist = get_str(rec, "datumBewerbungsfrist") or None
        bewerbungsprozess_raw = get_str(rec, "bewerbungsprozess")
        bewerbungsprozess = BEWERBUNGSPROZESS_LABELS.get(bewerbungsprozess_raw, bewerbungsprozess_raw or None)
        anzahl_posten = rec.get("anzahlPosten")
        beschaeftigungsart_label = map_arbeitszeit(get_str(rec, "teilzeitVollzeit")) or None
        beschaeftigungsdauer_label = map_befristung(get_str(rec, "beschaeftigungsdauer")) or None
        if constraints["dienstverhaeltnis_types"]:
            field_coverage["dienstverhaeltnis_types"] += 1
        if constraints["teilzeit"]:
            field_coverage["teilzeit"] += 1
        if constraints["beschaeftigungsdauer"]:
            field_coverage["beschaeftigungsdauer"] += 1
        if constraints["laufbahngruppe"]:
            field_coverage["laufbahngruppe (normalisiert)"] += 1
        if constraints["besoldung_von"]:
            field_coverage["besoldung"] += 1
        if constraints["veroeffentlicht_am"]:
            field_coverage["veroeffentlicht_am"] += 1
        if constraints["lat"] is not None:
            field_coverage["lat_lon"] += 1

        processed.append({
            "_id": f"job_{idx}",
            "title": title,
            "text": text,
            "ort": ort,
            "bundesland": bl,
            "title_tokens": title_tokens,
            "body_tokens": body_tokens,
            "constraints": constraints,
            "fachrichtung": fachrichtung or None,
            "bereich": get_list(rec, "aufgabenbereich") or None,
            "dienstverhaeltnis": dienstverhaeltnis_labels or None,
            "beschaeftigungsart": beschaeftigungsart_label,
            "beschaeftigungsdauer": beschaeftigungsdauer_label,
            "einsatzorte": einsatzorte_normalized or None,
            "dienststelle": behoerde,
            "url": behoerde_url,
            "kennung": kennung,
            "veroeffentlicht_am": veroeffentlicht_am_display,
            "bewerbungsfrist": bewerbungsfrist,
            "bewerbungsprozess": bewerbungsprozess,
            "anzahl_posten": anzahl_posten,
        })

    if processed:
        print("Feld-Abdeckung im Corpus (zur Verifikation der Feldnamen für "
              "Metadaten-Constraints, siehe get_job_constraints()). 'workplace' "
              "(Arbeitsform/Homeoffice) fehlt bewusst - kein solches Feld im Job-Export:")
        for key, count in field_coverage.items():
            pct = 100 * count / len(processed)
            print(f"  {key}: {count}/{len(processed)} ({pct:.1f}%)")

    print("Lade Queries...")
    queries = {}
    query_metadata = {}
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
            # Neues Query-Format liefert strukturierte Metadaten direkt mit
            # (statt sie aus dem pseudo-natürlichsprachlichen Text zu parsen);
            # ältere Query-Dateien ohne 'metadata'-Feld bleiben abwärtskompatibel.
            query_metadata[qid] = rec.get("metadata") or {}

    if not queries:
        sys.exit(f"FEHLER: Keine Queries gefunden in {queries_path}")

    n_with_metadata = sum(1 for m in query_metadata.values() if m)
    print(f"Queries geladen: {len(queries)} (davon {n_with_metadata} mit strukturierten Metadaten)")

    with open(output_dir / "corpus.jsonl", "w", encoding="utf-8") as f:
        for job in processed:
            f.write(json.dumps({
                "_id": job["_id"],
                "title": job["title"],
                "text": job["text"],
                "dienstort": job["ort"] or None,
                "bundesland": job["bundesland"] or None,
                # --- Zusätzliche strukturierte Felder für Filterung/Anzeige ---
                "dienstverhaeltnis": job["dienstverhaeltnis"],
                "bereich": job["bereich"],
                "fachrichtung": job["fachrichtung"],
                "beschaeftigungsart": job["beschaeftigungsart"],
                "beschaeftigungsdauer": job["beschaeftigungsdauer"],
                "einsatzorte": job["einsatzorte"],
                "dienststelle": job["dienststelle"],
                "url": job["url"],
                "kennung": job["kennung"],
                "veroeffentlicht_am": job["veroeffentlicht_am"],
                "bewerbungsfrist": job["bewerbungsfrist"],
                "bewerbungsprozess": job["bewerbungsprozess"],
                "anzahl_posten": job["anzahl_posten"],
            }, ensure_ascii=False) + "\n")

    with open(output_dir / "queries.jsonl", "w", encoding="utf-8") as f:
        for qid, text in queries.items():
            f.write(json.dumps({"_id": qid, "text": text, "metadata": query_metadata[qid]}, ensure_ascii=False) + "\n")

    idf = build_idf(processed)

    qrels = []
    for qid, query_text in progress(list(queries.items()), total=len(queries), desc="Qrels berechnen"):
        query_tokens = tokenize(query_text)
        metadata = query_metadata.get(qid)

        scored_all = []
        for job in processed:
            score, coverage = score_job(query_tokens, job, idf, metadata)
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