import json
import math
import random
import re
import argparse
import sys
import statistics
from pathlib import Path

# =====================================================
# CLI
# =====================================================

parser = argparse.ArgumentParser()
parser.add_argument("--input",  required=True, help="Pfad zur Interamt-Jobs JSON-Datei (Quelle für den Corpus)")
parser.add_argument("--queries", required=True, help="Pfad zur vorgefertigten queries.jsonl (Format: {\"_id\":..., \"text\":...})")
parser.add_argument("--output", required=True)
parser.add_argument("--size",   default=None)
parser.add_argument(
    "--top-k", type=int, default=100,
    help="Maximale Anzahl relevanter Jobs pro Query in den Qrels. Muss >= dem "
         "größten Cutoff der Evaluation sein, sonst deckelt die Qrels-Tiefe "
         "den Recall (Default: 100 für Recall@100)."
)
parser.add_argument(
    "--negatives", type=int, default=50,
    help="Anzahl explizit gesampelter Negativ-Beispiele (Score 0) pro Query."
)
parser.add_argument(
    "--min-score", type=int, default=2, choices=[1, 2, 3],
    help="Mindest-Score, ab dem ein Job in die Qrels aufgenommen wird. 2 = nur "
         "klare Treffer (Default). 1 = zusätzlich schwache Treffer als unterste "
         "Relevanzstufe (größeres |R|, feinere Graduierung für nDCG)."
)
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

# =====================================================
# QRELS-TIEFE (Recall@k)
# =====================================================
#
# TOP_K_PER_QUERY deckelt, wie viele relevante Jobs pro Query überhaupt in die
# Qrels geschrieben werden. Dieser Wert ist damit gleichzeitig eine OBERGRENZE
# für |R| -- und beeinflusst direkt, welche Recall-Werte überhaupt erreichbar
# sind:
#
#   Recall@k = |Treffer in Top-k| / |R|
#
# Ist |R| GRÖSSER als der Evaluations-Cutoff k, ist Recall@k mathematisch
# gedeckelt (bei |R| = 15 und k = 10 sind maximal 10/15 = 66,7 % erreichbar --
# unabhängig davon, wie gut die Pipeline ist). Der alte Wert 15 in Kombination
# mit Recall@10 hat also strukturell ein Drittel des Recalls verschenkt.
#
# Für eine Evaluation auf Recall@100 muss die Qrels-Tiefe mindestens 100
# betragen, sonst passiert das Umgekehrte: |R| < k macht Recall@100 trivial
# hoch und damit nichtssagend.
#
# WICHTIG: Das Anheben des Caps ERFINDET keine Relevanz. Es hebt nur die
# Deckelung auf. Wie viele Jobs tatsächlich in die Qrels kommen, entscheidet
# weiterhin allein relevance() zusammen mit MIN_RELEVANCE_SCORE -- liefert die
# Heuristik für eine Query nur 8 Treffer über der Schwelle, bleiben es 8.
# Die tatsächliche |R|-Verteilung wird am Ende ausgegeben (siehe SUMMARY).
TOP_K_PER_QUERY = args.top_k

# Mindest-Score, ab dem ein Job überhaupt als relevant gilt
# (auf 2 angehoben, da Score 1 vorher schon durch einen einzigen
# zufälligen Keyword-Treffer erreichbar war -> zu viel Rauschen)
MIN_RELEVANCE_SCORE = args.min_score

# Anzahl zufälliger Negativ-Beispiele (Score 0) pro Query.
# Skaliert mit TOP_K_PER_QUERY: bei tieferen Qrels braucht das LTR-Training
# (XGB-Fusion) entsprechend mehr harte Negative, damit das Positiv/Negativ-
# Verhältnis nicht kippt.
NEGATIVE_SAMPLES = args.negatives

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

# =====================================================
# DOMAIN-KEYWORDS (Freitext-Matching für Queries + Fallback für Jobs)
# =====================================================
# BUGFIX (3): der frühere "ausbildung"-Bucket ({"ausbildung", "auszubild",
# "duales studium", "studium", "praktikum", "student"}) wurde HIER entfernt.
# Er wurde bisher wie eine Fachdomäne behandelt, ist aber eine
# Beschäftigungsform -- siehe EMPLOYMENT_FORM_KEYWORDS weiter unten.
#
# BUGFIX (4): Zwei Lücken behoben, die zu unbeabsichtigt leeren
# query_domains führten und dadurch (zusammen mit BUGFIX (4b) unten) ganze
# Queries ohne jeden Qrels-Treffer verursachten:
#   a) "backend" hatte keinen generischen Entwickler-Marker -- eine Query
#      wie "Entwickler-Stellen" (ohne konkretes Framework wie React/Python)
#      matchte dadurch KEINE Domäne, obwohl "Entwickler" ein klares
#      IT-Signal ist.
#   b) drei im Corpus sehr häufige Kernbereiche des öffentlichen Dienstes
#      (Gesundheit/Rettungsdienst, Justiz/Sicherheit, Pädagogik/Erziehung)
#      hatten überhaupt keine Domäne -- Jobs UND Queries aus diesen
#      Bereichen wurden dadurch nie einander zugeordnet.
#
# BUGFIX (5): analyze_domain_coverage.py hat systematisch geprüft, welche
# fachrichtung-/aufgabenbereich-Werte im Corpus häufig sind, aber von keiner
# Domäne erkannt werden (47,8 % aller Docs betroffen bei aufgabenbereich!).
# Zwei Korrekturen:
#   a) "gesundheits" (mit s) matchte den häufigsten aufgabenbereich-Wert
#      "gesundheit, sport, soziales" NIE, weil dort kein "s" am Wortende
#      steht -- reiner Stemming-Fehler, zu "gesundheit" (ohne s) korrigiert.
#   b) Elf neue Domänen für bisher komplett unabgedeckte Kernbereiche
#      ergänzt (Bau, Bildung/Wissenschaft, Naturwissenschaften, Verkehr/
#      Logistik, Kunst/Kultur, Landwirtschaft, Presse, Kirche, Energie,
#      Sprachen, Außenpolitik, Feuerwehr, Finanzen, Vermessung,
#      Metalltechnik, Archiv).
#      WICHTIG: für Jobs ist das strukturierte aufgabenbereich-Feld die
#      präzisere Quelle -- siehe AUFGABENBEREICH_TO_DOMAIN weiter unten,
#      das per Exact-Match statt Keyword-Rateratei arbeitet. Die Marker
#      hier bleiben trotzdem nötig, weil (a) Queries keinen strukturierten
#      aufgabenbereich haben und (b) manche Jobs kein aufgabenbereich-Feld
#      gesetzt haben.
#
# BUGFIX (6): manuelle qrel-eval-Stichprobe zeigte, dass "koch" im
# "handwerk"-Bucket lag, zusammen mit "mechatroniker"/"bauer" -- fachlich
# aber völlig unabhängige Bereiche (Gastronomie vs. Metall-/Bautechnik).
# Eine Koch/Gastronomie-Query matchte dadurch JEDEN Handwerksjob (Azubi
# Mechatroniker, Leitungsbauer, Sanitär-Heizung-Klima) als "Domäne
# geteilt", obwohl inhaltlich keinerlei Übereinstimmung besteht. "koch"
# raus aus handwerk, eigene "gastronomie"-Domäne mit spezifischeren
# Markern.
#
# BUGFIX (8b): erneute qrel-eval-Stichprobe (nach BUGFIX 7) zeigte, dass
# der bloße String "design" als Marker zu generisch ist -- er matcht sowohl
# Grafik-/Kommunikationsdesign (Query q003: Grafikdesignerin) als auch
# völlig fachfremde Verwendungen wie "Template-Design" in einem Physik-
# Doktorandenprogramm ("Template-Design Organic Elektronics"). Das erzeugte
# einen shared_domains-Treffer zwischen einer Design-Query und einer
# naturwissenschaftlichen Forschungsstelle, rein weil beide zufällig das
# Wort "design" enthalten. "design" (bare) entfernt, nur noch spezifische
# Komposita/Begriffe, die eindeutig Grafik-/Kommunikationsdesign meinen.
DOMAIN_KEYWORDS = {
    "frontend": {"frontend", "ui", "ux", "javascript", "react", "angular", "vue", "typescript", "webentwick"},
    "backend": {"backend", "api", "database", "microservice", "node", "python", "fullstack",
                "entwickler", "programmierer", "softwareentwickler", "informatik", "telekommunikation"},
    "devops": {"devops", "kubernetes", "docker", "ci", "cd", "jenkins", "infrastructure", "cloud"},
    "it_admin": {"systemadministr", "it-admin", "it dienst", "it-dienst", "netzwerk", "sicherheit", "firewall"},
    # BUGFIX (8b): "design" (bare) entfernt -- zu generisch, matchte auch
    # technisch/wissenschaftliche Verwendungen ("Template-Design").
    "design": {"designer", "grafikdesign", "kommunikationsdesign", "grafik",
               "kommunikations", "art director", "visuell", "branding",
               "mediengestalter"},
    "admin": {"sachbearbeiter", "verwaltung", "administration", "behörde", "personal"},
    "project": {"projekt", "projektmanagement", "koordination", "organisator", "organisierend", "prozess", "prozessorient", "softskills"},
    # BUGFIX (6): "koch" entfernt (jetzt eigene "gastronomie"-Domäne)
    "handwerk": {"handwerk", "handwerker", "meister", "mechatroniker", "gärtner", "bauer"},
    "gastronomie": {"koch", "köchin", "gastronomie", "küche", "hotellerie", "catering"},
    # BUGFIX (4b): neue Domänen für bisher unabgedeckte Kernbereiche
    "gesundheit_pflege": {"pflege", "sanitäter", "rettungsdienst", "krankenpfleger",
                          "notfallsanitäter", "gesundheit", "medizinisch", "humanmedizin"},
    "justiz_sicherheit": {"justizvollzug", "vollzugsdienst", "gefangene", "polizeidienst",
                          "justizvollzugsdienst", "justiz"},
    "paedagogik": {"erzieher", "kindheitspädagog", "kita", "kindertagesstätte",
                   "sozialpädagog", "heilerziehung", "erziehung"},
    # BUGFIX (5b): neue Domänen aus der aufgabenbereich-Coverage-Analyse
    "bau": {"bauingenieur", "architektur", "hochbau", "tiefbau", "bauwesen", "bautechnisch"},
    "bildung_wissenschaft": {"bildung", "wissenschaft", "lehramt", "hochschule", "professur",
                             "schule", "sonderpädagogik"},
    "naturwissenschaften": {"naturwissenschaft", "chemie", "biologie", "physik", "labor"},
    "verkehr_logistik": {"verkehr", "transport", "logistik"},
    "kunst_kultur": {"kunst", "kultur", "museum", "theater"},
    "landwirtschaft": {"landwirtschaft", "tierzucht", "agrar", "forstdienst", "veterinär"},
    "presse_oeffentlichkeitsarbeit": {"presse", "öffentlichkeitsarbeit"},
    "kirche": {"kirchlich", "pfarr", "diakonie", "kirchengemeinde"},
    "energie": {"energieversorgung", "energietechnik"},
    "sprachen_uebersetzung": {"übersetz", "dolmetsch", "sprachendienst"},
    "aussenpolitik": {"auswärtig", "außenpolitik", "diplomat"},
    "feuerwehr": {"feuerwehr", "brandmeister", "brandschutz", "feuerwehrtechnisch"},
    "finanzen": {"finanzen", "haushalt", "steuer", "buchhaltung", "controlling"},
    "vermessung": {"vermessung", "geodäsie", "kataster"},
    "metalltechnik": {"metalltechnik", "schlosser", "schweiß"},
    "archiv": {"archivar"},
}

# =====================================================
# AUFGABENBEREICH -> DOMAIN (Exact-Match, nur für Jobs)
# =====================================================
# BUGFIX (5c): aufgabenbereich ist ein kontrolliertes Vokabular mit nur 22
# distinkten Werten (siehe analyze_domain_coverage.py), aber betraf 47,8 %
# aller Docs mit fehlender Domain-Zuordnung. Für Jobs ist ein Exact-Match
# gegen dieses Feld robuster als Keyword-Raten im Freitext -- kein Risiko
# von False-Positives durch generische Wortteile. Wird als ZUSÄTZLICHE
# Domain-Quelle behandelt (Union mit detect_domains(), siehe unten), nicht
# als Ersatz, da manche fachliche Unterscheidungen (z.B. frontend vs.
# backend innerhalb von "it und telekommunikation") aufgabenbereich allein
# nicht auflösen kann.
#
# "technischer dienst" und "allgemeine dienste"/"gehobener dienst" etc.
# (aus der fachrichtung-Auswertung) bewusst NICHT gemappt: das sind
# Laufbahngruppen-/Besoldungsebenen-Bezeichnungen, keine fachlichen
# Domänen -- die lassen sich nicht sinnvoll einer Domäne zuordnen, egal
# wie viele Keywords man ergänzt.
AUFGABENBEREICH_TO_DOMAIN = {
    "gesundheit, sport, soziales": "gesundheit_pflege",
    "bau und architektur": "bau",
    "bildung und wissenschaft": "bildung_wissenschaft",
    "it und telekommunikation": "backend",
    "zentrale dienste und personal": "admin",
    "naturwissenschaften": "naturwissenschaften",
    "verkehr, transport und logistik": "verkehr_logistik",
    "kunst und kultur": "kunst_kultur",
    "landwirtschaft und tierzucht": "landwirtschaft",
    "justiz": "justiz_sicherheit",
    "presse-/ öffentlichkeitsarbeit": "presse_oeffentlichkeitsarbeit",
    "kirchen": "kirche",
    "energieversorgung": "energie",
    "sprachendienst, übersetzung": "sprachen_uebersetzung",
    "auswärtige angelegenheiten / außenpolitik": "aussenpolitik",
}

def domains_from_aufgabenbereich(aufgaben_list):
    """Liefert die Domänen, die sich per Exact-Match aus den (bereits
    kleingeschriebenen) aufgabenbereich-Werten eines Jobs ergeben."""
    domains = set()
    for a in (aufgaben_list or []):
        d = AUFGABENBEREICH_TO_DOMAIN.get(a.strip().lower())
        if d:
            domains.add(d)
    return domains


# BUGFIX (3, Fortsetzung): Beschäftigungsform (Ausbildung/Praktikum/Duales
# Studium/Student) ist keine Fachrichtung, sondern eine Anstellungsart. Wird
# getrennt von den fachlichen DOMAIN_KEYWORDS behandelt (siehe
# detect_employment_form() und die entsprechende Prüfung in relevance()),
# damit z.B. eine Query, die beiläufig "Studium" erwähnt, nicht mit JEDEM
# dualen Studiengang unabhängig von der Fachrichtung "Domäne teilt".
EMPLOYMENT_FORM_KEYWORDS = {
    "ausbildung", "auszubild", "duales studium", "praktikum", "student", "werkstudent",
}

# Mapping von Employment-Form-Begriffen aus der Query auf die strukturierten
# dienstverhaeltnis-Labels im Corpus (siehe DIENSTVERHAELTNIS_TYPE_LABELS).
EMPLOYMENT_FORM_TO_LABELS = {
    "ausbildung":     {"ausbildung", "beamtenanwärter"},
    "auszubild":      {"ausbildung", "beamtenanwärter"},
    "duales studium": {"duales studium"},
    "praktikum":      {"praktikum"},
    "student":        {"duales studium", "praktikum"},
    "werkstudent":    {"praktikum", "duales studium"},
}

# BUGFIX (3, Fortsetzung): "Studium"/"Ausbildung"/"Praktikum" wurden zwar aus
# den fachlichen DOMAIN_KEYWORDS entfernt, blieben aber als ganz normale
# Content-Keywords bestehen -- und stehen praktisch in JEDEM Duale-Studium-
# bzw. Ausbildungs-Jobtitel (Gewicht 2.5 als Titel-Keyword), unabhängig von
# der Fachrichtung. Eine Query, die "Studium Informatik" sagt, matchte so
# über das reine Wort "Studium" jeden beliebigen dualen Studiengang (z.B.
# "Duales Studium Bachelor of Laws"), obwohl "Informatik" gar nicht
# überlappte. Diese Begriffe werden daher zusätzlich aus der generischen
# Keyword-Übereinstimmung ausgeschlossen -- die eigentliche Beschäftigungs-
# form wird stattdessen strukturiert über EMPLOYMENT_FORM_KEYWORDS /
# dienstverhaeltnis geprüft (siehe relevance()).
EMPLOYMENT_FORM_STOPWORDS = {
    "ausbildung", "ausbildungen", "auszubild", "auszubildende", "auszubildender",
    "studium", "studiums", "praktikum", "praktika", "praktikant", "praktikantin",
    "student", "studentin", "studenten", "werkstudent", "werkstudentin",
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
    # Sehr generische Struktur-/Floskelwörter in Jobtiteln, die unabhängig
    # von der Fachrichtung auftreten (z.B. "Schwerpunkt X" bei praktisch
    # jedem Ausschreibungstyp, "Position" bei internationalen/akademischen
    # Stellen) und sonst als generischer Keyword-Overlap fehlinterpretiert
    # werden (BUGFIX 3, Fortsetzung).
    "schwerpunkt","schwerpunkte","schwerpunktes","schwerpunktmäßig",
    "position","positionen",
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
              and t.lower() not in EMPLOYMENT_FORM_STOPWORDS
              and t.lower() not in LOCATION_TERMS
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
# NEGATION & GEO-CONSTRAINTS (BUGFIX 1 + 2)
# =====================================================
#
# BUGFIX (1): Negierte Nominalphrasen ("keine Gemeinde", "nicht in der Nähe
# von X") wurden vorher wie normaler Text behandelt -- die enthaltenen Wörter
# zählten als positiver Keyword-/Standort-Match. Eine Query wie "keine
# Gemeinde oder Stadt in der Nähe von Schwerin" matchte dadurch bevorzugt
# genau die Jobs, die sie ausschließen sollte.
#
# BUGFIX (2): Standort-Handling war bisher nur String-Gleichheit auf
# ort/bundesland plus additivem Bonus -- nie eine harte Bedingung, und hat
# die bereits vorhandenen echten Koordinaten aus einsatzorte[] ignoriert.
# Radius-Angaben ("Umkreis 5km", "in der Nähe von X") wurden dadurch gar
# nicht durchgesetzt.

NEGATION_CUE_RE = re.compile(
    r"\b(?:keine|kein|keinen|keinem|keiner|keines|ohne|nicht)\b",
    flags=re.IGNORECASE
)
NEGATION_WINDOW_CHARS = 60

def extract_negation_spans(text):
    """
    Gibt die Textabschnitte zurück, die auf ein Negationswort
    (keine/kein/ohne/nicht) folgen -- typischerweise die negierte
    Nominalphrase. Wird an Satzzeichen oder einem nachfolgenden "und"/"oder"
    abgeschnitten, das nicht selbst Teil einer weiteren Negation ist.
    Heuristik: erkennt keine komplexen Satzstrukturen, deckt aber die in der
    Praxis beobachteten Fälle ("keine X", "keine X oder Y in der Nähe von Z")
    zuverlässig ab.
    """
    spans = []
    for m in NEGATION_CUE_RE.finditer(text):
        window = text[m.end(): m.end() + NEGATION_WINDOW_CHARS]
        # Nur an echten Satzzeichen oder "und" abschneiden. "oder" bleibt
        # bewusst NICHT als Abbruchkriterium stehen: Formulierungen wie
        # "keine Gemeinde ODER Stadt in der Nähe von X" reihen Alternativen
        # innerhalb derselben negierten Nominalphrase auf -- ein Cut an
        # "oder" hätte "Stadt in der Nähe von X" (und damit den Ortsnamen)
        # fälschlich aus dem negierten Bereich herausgeschnitten.
        cut = re.search(
            r"[.;:!?]|\bund\b(?!\s+(?:keine|kein|keinen|keinem|keiner|keines|ohne|nicht)\b)",
            window, flags=re.IGNORECASE
        )
        if cut:
            window = window[:cut.start()]
        if window.strip():
            spans.append(window)
    return spans

def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))

GEO_RADIUS_RE = re.compile(
    r"\bumkreis\s+(?:von\s+)?(\d+)\s*km\b(?:\s+(?:von|um)\s+([A-Za-zÄÖÜäöüß\-\s]{3,30}?))?(?=[.,;]|\s+(?:und|oder)\b|$)",
    flags=re.IGNORECASE
)
# Umgekehrte Wortreihenfolge: "Schwerin Umkreis 5km" statt "Umkreis 5km von
# Schwerin". Ortsname steht hier VOR der Radius-Angabe.
GEO_RADIUS_REVERSED_RE = re.compile(
    r"\b([A-Za-zÄÖÜäöüß\-]{3,30})\s+umkreis\s+(\d+)\s*km\b",
    flags=re.IGNORECASE
)
GEO_NEAR_RE = re.compile(
    r"\bin\s+der\s+nähe\s+von\s+([A-Za-zÄÖÜäöüß\-\s]{3,30}?)(?=[.,;]|\s+(?:und|oder)\b|$)",
    flags=re.IGNORECASE
)
# "in und um (10 km) Dresden" / "in und um Dresden" -- alternative deutsche
# Formulierung fuer "im Umkreis von X", die das Wort "Umkreis" gar nicht
# enthaelt. Die Radius-Angabe in Klammern ist optional; ohne sie greift der
# DEFAULT_NEAR_RADIUS_KM-Wert wie bei GEO_NEAR_RE.
GEO_UM_RE = re.compile(
    r"\bin\s+und\s+um\s*(?:\((\d+)\s*km\)\s*)?([A-Za-zÄÖÜäöüß\-]{3,30})",
    flags=re.IGNORECASE
)
DEFAULT_NEAR_RADIUS_KM = 30.0

# Tolerante Radius-Zahl-Erkennung: deckt Tippfehler wie "Umskreis" und
# "vonn 50 km" ab, indem zwischen "um(s)kreis" und der Zahl beliebiger Text
# (kurzer Gap) zugelassen wird, statt exakt "von "/"um " zu verlangen.
GEO_RADIUS_NUM_TOLERANT_RE = re.compile(
    r"\bum(?:s)?kreis\b.{0,15}?(\d+)\s*km\b",
    flags=re.IGNORECASE
)
# "wohne in X" / "wohnhaft in X" / "Wohnort X" -- häufige Formulierung für
# die Ankerstadt, wenn die Radius-Angabe selbst keinen Ort direkt enthält
# (z.B. "Ich wohne in Schwerin ... im Umkreis von 50 km").
RESIDENCE_RE = re.compile(
    r"\b(?:wohne|wohnhaft|wohnort)\b(?:\s+in)?\s+([A-Za-zÄÖÜäöüß\-]{3,30})",
    flags=re.IGNORECASE
)

def extract_geo_constraints(text, ort_coords):
    """
    Erkennt explizite Umkreis-Angaben ("Umkreis 5km von X") und "in der Nähe
    von X"-Formulierungen und löst den Ortsnamen -- falls er im Corpus mit
    Koordinaten bekannt ist -- zu einer echten Radius-Bedingung auf.
    negate=True, wenn die Angabe innerhalb einer Negation steht, d.h. der Job
    GERADE NICHT in diesem Radius liegen soll (BUGFIX 1 + 2 kombiniert).
    Orte, die im Corpus nicht mit Koordinaten auflösbar sind, führen zu
    keinem Constraint (fail-open), statt eine geratene Position anzunehmen.

    BUGFIX (2, Fortsetzung): Radius-Angaben stehen in der Praxis oft OHNE
    direkt angehängten Ortsnamen ("Ich wohne in Schwerin ... im Umkreis von
    50 km") -- der Anker-Ort kommt dann aus einem separaten "wohne in X"-
    Satzteil. Zusätzlich werden Tippfehler wie "Umskreis"/"vonn" toleriert.
    """
    negated_spans = extract_negation_spans(text)

    def _is_negated(match_text):
        return any(match_text.lower() in span.lower() for span in negated_spans)

    constraints = []
    for m in GEO_RADIUS_RE.finditer(text):
        radius_km = float(m.group(1))
        ort_name = (m.group(2) or "").strip().lower()
        coords = ort_coords.get(ort_name)
        if coords is None:
            continue
        constraints.append({
            "ort": ort_name, "coords": coords, "radius_km": radius_km,
            "negate": _is_negated(m.group(0)),
        })
    for m in GEO_NEAR_RE.finditer(text):
        ort_name = m.group(1).strip().lower()
        coords = ort_coords.get(ort_name)
        if coords is None:
            continue
        constraints.append({
            "ort": ort_name, "coords": coords, "radius_km": DEFAULT_NEAR_RADIUS_KM,
            "negate": _is_negated(m.group(0)),
        })
    for m in GEO_UM_RE.finditer(text):
        ort_name = m.group(2).strip().lower()
        coords = ort_coords.get(ort_name)
        if coords is None:
            continue
        radius_km = float(m.group(1)) if m.group(1) else DEFAULT_NEAR_RADIUS_KM
        constraints.append({
            "ort": ort_name, "coords": coords, "radius_km": radius_km,
            "negate": _is_negated(m.group(0)),
        })
    for m in GEO_RADIUS_REVERSED_RE.finditer(text):
        ort_name = m.group(1).strip().lower()
        radius_km = float(m.group(2))
        coords = ort_coords.get(ort_name)
        if coords is None:
            continue
        constraints.append({
            "ort": ort_name, "coords": coords, "radius_km": radius_km,
            "negate": _is_negated(m.group(0)),
        })

    # Fallback: eine "nackte" Radius-Angabe ohne direkt angehängten Ort, bei
    # der die anderen drei Muster nichts gefunden haben. Ankerstadt zuerst
    # über "wohne/wohnhaft/Wohnort X", sonst über den ersten im Corpus
    # bekannten Ortsnamen, der irgendwo im Query-Text vorkommt.
    if not constraints:
        radius_m = GEO_RADIUS_NUM_TOLERANT_RE.search(text)
        if radius_m:
            anchor = None
            res_m = RESIDENCE_RE.search(text)
            if res_m and res_m.group(1).strip().lower() in ort_coords:
                anchor = res_m.group(1).strip().lower()
            if anchor is None:
                text_lower = text.lower()
                for cand in ort_coords:
                    if re.search(rf"\b{re.escape(cand)}\b", text_lower):
                        anchor = cand
                        break
            coords = ort_coords.get(anchor) if anchor else None
            if coords is not None:
                constraints.append({
                    "ort": anchor, "coords": coords,
                    "radius_km": float(radius_m.group(1)),
                    "negate": _is_negated(radius_m.group(0)),
                })

    return constraints

def job_min_distance_km(p, target_coords):
    """Kürzeste Distanz zwischen einem der Einsatzorte des Jobs (echte
    Koordinaten aus einsatzorte[]) und einem Ziel-Koordinatenpaar. None, wenn
    der Job keine aufgelösten Koordinaten hat."""
    best = None
    for eo in (p.get("einsatzorte") or []):
        lat, lon = eo.get("latitude"), eo.get("longitude")
        if lat is None or lon is None:
            continue
        d = _haversine_km(lat, lon, target_coords[0], target_coords[1])
        if best is None or d < best:
            best = d
    return best

def geo_constraints_violated(p, geo_constraints):
    """
    True, wenn der Job eine harte Geo-Bedingung der Query verletzt:
    - positive Bedingung ("Umkreis Xkm von Y"): Job MUSS innerhalb liegen;
      Jobs ohne auflösbare Koordinaten werden NICHT ausgeschlossen
      (fail-open), da sonst zu viele Jobs ohne Koordinaten verloren gingen.
    - negierte Bedingung ("keine ... in der Nähe von Y"): Job DARF NICHT
      innerhalb liegen.
    """
    for c in geo_constraints:
        dist = job_min_distance_km(p, c["coords"])
        if dist is None:
            continue
        within = dist <= c["radius_km"]
        if c["negate"] and within:
            return True
        if not c["negate"] and not within:
            return True
    return False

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

# Sanity-Check: eine Qrels-Tiefe, die größer ist als der Corpus, ist sinnlos --
# und eine Corpus-Größe nahe TOP_K_PER_QUERY macht Recall@100 bedeutungslos,
# weil dann ein großer Teil des Corpus als relevant markiert werden könnte.
if TOP_K_PER_QUERY >= len(records):
    print(
        f"WARNUNG: --top-k ({TOP_K_PER_QUERY}) ist >= Corpus-Größe ({len(records)}). "
        f"Damit ist Recall@k praktisch bedeutungslos. Corpus vergrößern oder "
        f"--top-k senken."
    )
elif TOP_K_PER_QUERY > len(records) * 0.1:
    print(
        f"WARNUNG: --top-k ({TOP_K_PER_QUERY}) entspricht mehr als 10 % des "
        f"Corpus ({len(records)} Stellen). Ein so großer relevanter Anteil ist "
        f"für eine IR-Evaluation untypisch und verzerrt die Precision-Werte."
    )

# =====================================================
# ORTS-VOKABULAR (muss vor VORVERARBEITUNG stehen, BUGFIX 3-Folgefehler)
# =====================================================
# Wird aus den ROHEN Records berechnet (nicht aus `processed`), da
# extract_keywords() bereits innerhalb der VORVERARBEITUNG-Schleife für
# desc_kws aufgerufen wird und LOCATION_TERMS zu diesem Zeitpunkt schon
# existieren muss, um Ortsnamen von der generischen Keyword-Extraktion
# auszuschließen (siehe Kommentar bei LOCATION_TERMS unten).
ALL_ORTE = set()
ALL_BUNDESLAENDER = set()
for _rec in records:
    _ort, _bl = get_ort(_rec)
    if _ort:
        ALL_ORTE.add(_ort.lower())
    if _bl:
        ALL_BUNDESLAENDER.add(_bl.lower())

# Einzelne Wort-Tokens aus Orts-/Bundesland-Namen (z.B. "neuenahr" aus
# "Bad Neuenahr-Ahrweiler"), damit auch Teilbegriffe erkannt werden.
#
# BUGFIX (3, Fortsetzung): Ortsnamen wie "Plauen" sind im Corpus oft selten
# (hoher IDF-Boost) und wurden bisher wie ganz normale Titel-/Fachrichtungs-
# Keywords behandelt. Dadurch reichte eine reine Orts-Übereinstimmung
# ("Plauen" in Query UND Jobtitel) allein aus, um die Score-Schwelle zu
# knacken -- unabhängig vom fachlichen Inhalt (z.B. Chemie-/Abfalljobs bei
# einer Informatik-Query). LOCATION_TERMS wird deshalb jetzt zusätzlich aus
# extract_keywords() und job_keyword_weights() ausgeschlossen; Standort-
# Relevanz läuft ausschließlich über die dedizierten ort/bundesland-Felder
# und die Geo-Constraints (siehe relevance()).
LOCATION_TERMS = set()
for _loc in ALL_ORTE | ALL_BUNDESLAENDER:
    LOCATION_TERMS.add(_loc)
    for _w in re.findall(r"[A-Za-zÄÖÜäöüß]{5,}", _loc):
        LOCATION_TERMS.add(_w.lower())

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

# Zentraler _id -> Job-Lookup. Ersetzt die bisherigen
# `next(x for x in processed if x["_id"] == docid)`-Scans, die bei jedem
# Aufruf linear über den gesamten Corpus liefen. Im Negative-Sampling stand
# ein solcher Scan als Sortier-Key -- also O(n) INNERHALB eines Sorts über
# bis zu n Kandidaten, pro Query. Mit TOP_K_PER_QUERY = 100 und
# NEGATIVE_SAMPLES = 50 wächst der Kandidatenpool deutlich, wodurch dieser
# Pfad ohne Index zum dominierenden Laufzeitfaktor des ganzen Skripts wird.
BY_ID = {p["_id"]: p for p in processed}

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
# ORT-KOORDINATEN (BUGFIX 2)
# =====================================================
# Ortsname -> (lat, lon) Lookup aus den bereits im Corpus vorhandenen, echten
# Koordinaten (einsatzorte[]), damit Radius-Angaben in Queries ("Umkreis 5km
# von Schwerin") geometrisch geprüft werden können, statt nur String-
# Gleichheit auf den Ortsnamen zu machen. Orte, die im Corpus nicht
# vorkommen, bleiben unauflösbar -> zugehörige Geo-Constraints werden dann
# beim Query-Parsing übersprungen (siehe extract_geo_constraints).
ORT_COORDS = {}
for p in processed:
    for eo in (p.get("einsatzorte") or []):
        ort_key = (eo.get("ort") or "").strip().lower()
        lat, lon = eo.get("latitude"), eo.get("longitude")
        if ort_key and lat is not None and lon is not None and ort_key not in ORT_COORDS:
            ORT_COORDS[ort_key] = (lat, lon)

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
# ALL_ORTE / ALL_BUNDESLAENDER / LOCATION_TERMS wurden bereits vor
# VORVERARBEITUNG berechnet (siehe oben) und stehen hier zur Verfügung.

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
    Extrahiert Keywords aus Query mit zusätzlicher Query-spezifischen
    Bereinigung.
    BUGFIX (1): negierte Nominalphrasen (keine/kein/ohne/nicht + Text) werden
    VOR der Keyword-Extraktion aus dem normalisierten Text entfernt, damit
    negierte Begriffe (z.B. "Gemeinde" in "keine Gemeinde") nicht mehr als
    positiver Keyword-Overlap zählen.
    """
    normalized = _normalize_query_text(text)
    for span in extract_negation_spans(normalized):
        normalized = normalized.replace(span, " ")

    keywords = extract_keywords(normalized, n=n)

    # Entfernt Query-spezifisches Boilerplate aus den Keywords
    filtered = [k for k in keywords if k.lower() not in QUERY_BOILERPLATE]

    return filtered if filtered else keywords

def extract_query_locations(text):
    """
    BUGFIX (1): gibt jetzt vier Sets zurück -- positive und negierte Orte/
    Bundesländer getrennt. Ein Ort, der innerhalb einer Negation genannt
    wird ("keine ... in der Nähe von Schwerin"), landet in negated_orte statt
    orte, damit er später keinen Standort-Bonus mehr auslöst.
    """
    negated_spans = extract_negation_spans(text)

    def _in_negated_span(term):
        return any(term in span.lower() for span in negated_spans)

    text_lower = text.lower()
    orte, negated_orte = set(), set()
    for o in ALL_ORTE:
        if o and re.search(rf"\b{re.escape(o)}\b", text_lower):
            (negated_orte if _in_negated_span(o) else orte).add(o)

    bls, negated_bls = set(), set()
    for b in ALL_BUNDESLAENDER:
        if b and re.search(rf"\b{re.escape(b)}\b", text_lower):
            (negated_bls if _in_negated_span(b) else bls).add(b)
    if re.search(r"\bmv\b", text_lower):
        bls.add("mecklenburg-vorpommern")

    return orte, bls, negated_orte, negated_bls


# BUGFIX (4d): Marker, die als Kompositum-SUFFIX zu viele fachfremde
# Treffer produzieren, weil sie in gängigen deutschen Komposita mit
# VÖLLIG ANDERER Bedeutung vorkommen. "meister" ist das Paradebeispiel:
# als Suffix matcht es korrekt in "Handwerksmeister", aber auch in
# "Brandmeister" (Feuerwehr-Dienstgrad), "Bürgermeister" (Verwaltung),
# "Kapellmeister" (Musik) -- keines davon hat etwas mit der `handwerk`-
# Domäne zu tun. Für diese Marker wird deshalb weiterhin eine Wortgrenze
# an BEIDEN Enden verlangt (nur das exakte, eigenständige Wort "meister"
# matcht, keine Komposita in beide Richtungen). Bei Bedarf um weitere
# Marker ergänzen, die im Corpus ähnliche Fehltreffer zeigen.
AMBIGUOUS_SUFFIX_MARKERS = {"meister"}

def detect_domains(text):
    """
    Ermittelt grobe fachliche Domänen aus Query-/Job-Texten.
    Diese Signale helfen gegen generische Fehlmatches wie Designer-Queries
    auf Brandmeister-Jobs oder IT-Queries auf nicht-technische Ausbildung.

    BUGFIX (4a): vorher wurde jeder Marker mit `\\b{marker}\\b` geprüft --
    also mit einer harten Wortgrenze an BEIDEN Enden. Das hat verhindert,
    dass Komposita ("Landschafts-BAUER", Marker am WORTENDE) und flektierte
    Formen ("HANDWERK-liche", Marker am WORTANFANG) erkannt wurden, weil der
    Marker dort nicht als eigenständiges Wort, sondern nur als Wortteil
    vorkommt.

    BUGFIX (4a, Fortsetzung): eine erste Lockerung auf `\\b{marker}` (Grenze
    NUR am Anfang) deckte den Präfix-Fall ab ("handwerk-liche"), aber nicht
    den Suffix-Fall: bei "Landschaftsbauer" steht der Marker "bauer" am
    WORTENDE, davor ("landschafts") gibt es aber keine Wortgrenze (beides
    Wortzeichen) -- der Regex griff also weiterhin nicht.

    Der jetzige Fix verlangt eine Wortgrenze an MINDESTENS EINEM der beiden
    Enden (Anfang ODER Ende), statt an einem fest vorgegebenen:
    `\\b{marker}|{marker}\\b`. Das deckt beide Kompositum-Richtungen ab:
      - Präfix-Fall ("handwerk-liche"): Grenze vor "handwerk" vorhanden
      - Suffix-Fall ("landschafts-bauer"): Grenze nach "bauer" vorhanden
        (Wortende)
    Gleichzeitig verhindert es weiterhin Treffer MITTEN in einem Wort ohne
    jede Grenze (z.B. "ui" in "Bauingenieur" hat weder davor noch danach
    eine Wortgrenze -- beide Nachbarn sind Buchstaben -- und matcht daher
    korrekt nicht).
    """
    text_lower = text.lower()
    domains = set()
    for domain, markers in DOMAIN_KEYWORDS.items():
        for marker in markers:
            escaped = re.escape(marker)
            if marker in AMBIGUOUS_SUFFIX_MARKERS:
                # BUGFIX (4d): mehrdeutige Marker -- nur exaktes Wort, keine
                # Komposita in irgendeine Richtung.
                pattern = rf"\b{escaped}\b"
            else:
                pattern = rf"\b{escaped}|{escaped}\b"
            if re.search(pattern, text_lower):
                domains.add(domain)
                break
    return domains

def detect_employment_form(text):
    """
    BUGFIX (3): erkennt Beschäftigungsform-Begriffe (Ausbildung/Praktikum/
    Duales Studium/Student) GETRENNT von der fachlichen Domäne. Wird gegen
    das strukturierte Feld "dienstverhaeltnis" der Jobs geprüft statt gegen
    generische Domain-Keywords.
    """
    text_lower = text.lower()
    forms = set()
    for term in EMPLOYMENT_FORM_KEYWORDS:
        if re.search(rf"\b{re.escape(term)}\b", text_lower):
            forms.add(term)
    return forms

query_index = {}
for qid, text in queries.items():
    kws = extract_query_keywords(text)
    orte, bls, neg_orte, neg_bls = extract_query_locations(text)
    normalized = _normalize_query_text(text)
    query_index[qid] = {
        "keywords": set(k.lower() for k in kws),
        "orte": orte,
        "bundeslaender": bls,
        "negated_orte": neg_orte,
        "negated_bundeslaender": neg_bls,
        "domains": detect_domains(normalized),
        "employment_form": detect_employment_form(normalized),
        # BUGFIX (2): Geo-Constraints werden auf dem ROHEN Query-Text
        # extrahiert, da _normalize_query_text "Umkreis X km"-Angaben
        # entfernt (das ist für die Keyword-Extraktion gewollt, würde hier
        # aber die Radius-Info zerstören).
        "geo_constraints": extract_geo_constraints(text, ORT_COORDS),
    }

# =====================================================
# RELEVANZLOGIK: Query (Freitext) ↔ Job (Stelle)
# =====================================================

def job_keyword_weights(p):
    weights = {}

    def add(term, weight):
        term = term.strip().lower()
        if not term or term in STOPWORDS or term in QUERY_BOILERPLATE or term in EMPLOYMENT_FORM_STOPWORDS or term in LOCATION_TERMS:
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
    # BUGFIX (5c): Domänen für Jobs kommen jetzt aus ZWEI Quellen -- dem
    # präzisen Exact-Match über aufgabenbereich (structured_domains) UND
    # dem bisherigen Keyword-Matching über Titel/Fachrichtung/Beschreibung
    # (keyword_domains). Union, weil aufgabenbereich manche Unterscheidungen
    # (z.B. frontend vs. backend innerhalb "it und telekommunikation")
    # nicht auflösen kann und Jobs ohne gesetztes aufgabenbereich-Feld
    # sonst komplett ohne Domain blieben.
    structured_domains = domains_from_aufgabenbereich(p["aufgaben"])
    keyword_domains = detect_domains(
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
    p["domains"] = structured_domains | keyword_domains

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

# BUGFIX (7): weighted_overlap war bisher eine UNBEGRENZTE Summe über ALLE
# geteilten Keywords. Bei langen, listenartigen "Profil"-Queries (viele
# Job-Titel-Synonyme, ganze Lebensgeschichten mit Nebenjobs/Umzugsdatum/
# Gehaltswunsch) erhöht jedes zusätzliche geteilte Wort die Summe weiter,
# unabhängig davon wie schwach der einzelne Match ist. Dadurch konnten
# lange Queries allein durch die schiere ANZAHL an Termen die Score-2-
# Schwelle knacken, selbst wenn keiner der einzelnen Treffer besonders
# aussagekräftig war und die Domäne nicht übereinstimmte (z.B. q003:
# Grafikdesign-Query matchte eine Cyber-Security-Verwaltungsstelle und eine
# Physik-Doktorandenstelle mit rel=2). Kurze, präzise Queries sind von
# diesem Effekt kaum betroffen -- das Problem trifft strukturell gerade die
# langen Profil-Texte, die im Benchmark ein Kern-Use-Case sind.
#
# Fix: weighted_overlap wird auf die TOP_N_TERMS_FOR_SCORING stärksten
# Terme gedeckelt statt über alle geteilten Terme zu summieren. Damit kann
# eine Query mit 25 erkannten Keywords nicht mehr allein durch Masse
# gewinnen -- sie braucht eine Handvoll wirklich starker (seltener, hoch
# gewichteter) Übereinstimmungen, genau wie eine kurze Query auch.
TOP_N_TERMS_FOR_SCORING = 6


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
    - BUGFIX (1): negierte Standorte werten ab statt zu bonusieren
    - BUGFIX (2): explizite Radius-Angaben werden als harte Geo-Constraint
      gegen echte Koordinaten geprüft
    - BUGFIX (3): Beschäftigungsform (Ausbildung/Praktikum/...) wird gegen
      das strukturierte Feld geprüft statt als Fachdomäne behandelt
    - BUGFIX (5): job_domains enthält jetzt auch die per Exact-Match aus
      aufgabenbereich abgeleiteten Domänen (siehe domains_from_aufgabenbereich)
    - BUGFIX (7): weighted_overlap ist jetzt auf die Top-N stärksten Terme
      gedeckelt statt eine unbegrenzte Summe -- verhindert, dass lange
      Profil-Queries allein durch Termanzahl die Schwelle knacken
    - BUGFIX (8a): die Domänen-Mismatch-Sicherheitsleine ("Downgrade, wenn
      Query eine Domäne hat, aber kein Job-Domain-Match") prüfte bisher
      den ROHEN, ungedeckelten keyword_overlap. Bei langen Queries (25
      Keywords) liegt dieser fast immer > 2, wodurch die Sicherheitsleine
      nie griff -- unabhängig vom BUGFIX (7)-Cap auf weighted_overlap.
      Jetzt wird derselbe TOP_N_TERMS_FOR_SCORING-Cap auch hier angewendet
      (capped_keyword_overlap), damit lange und kurze Queries bei dieser
      Prüfung gleich behandelt werden.
    - BUGFIX (9): qrel-eval-Stichprobe zeigte, dass eine knappe, stichwort-
      artige Query mit klarem Domänen-Signal und starkem Geo-Signal
      (z.B. q039: "Ausbildung/Studium Informatik, Umkreis Plauen +10km")
      trotz Domänen-Mismatch fachfremde Jobs (Amtsärztlicher Dienst,
      Ärztlicher Gutachter) mit rel=2 matchte -- weil der location_bonus
      bedingungslos NACH der Domänen-Mismatch-Abwertung addiert wurde und
      bei kurzen Queries mit wenig Gegengewicht die Schwelle allein über
      den Ortstreffer knacken konnte. location_bonus wird jetzt auf 0
      gesetzt, sobald die Query eine klare Domäne hat, aber keine
      Domänen-Übereinstimmung mit dem Job besteht -- ein reiner Ortstreffer
      darf einen klaren fachlichen Mismatch nicht mehr überschreiben.
    """
    shared = qinfo["keywords"] & p["job_kw_set"]
    keyword_overlap = len(shared)

    term_scores = sorted(
        (idf(term) * p["job_kw_weights"].get(term, 1.0) for term in shared),
        reverse=True
    )
    weighted_overlap = sum(term_scores[:TOP_N_TERMS_FOR_SCORING])

    # BUGFIX (8a): gedeckelte Version von keyword_overlap für die
    # Domänen-Mismatch-Prüfung weiter unten -- siehe Docstring.
    capped_keyword_overlap = min(keyword_overlap, TOP_N_TERMS_FOR_SCORING)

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

    # BUGFIX (3): Beschäftigungsform ist keine Fachdomäne. Wenn die Query eine
    # Beschäftigungsform nennt, der Job aber strukturell eine andere hat, ist
    # das ein Signal gegen Relevanz -- unabhängig vom fachlichen Overlap.
    query_ef = qinfo.get("employment_form", set())
    if query_ef:
        job_ef_labels = {lbl.lower() for lbl in (p.get("dienstverhaeltnis") or [])}
        wanted_labels = set()
        for term in query_ef:
            wanted_labels |= EMPLOYMENT_FORM_TO_LABELS.get(term, set())
        if job_ef_labels and wanted_labels and not (job_ef_labels & wanted_labels):
            weighted_overlap *= 0.5

    # Standort-Match
    loc_match = bool(qinfo["orte"] & {p["ort"].lower()}) if p["ort"] else False
    bl_match  = bool(qinfo["bundeslaender"] & {p["bundesland"].lower()}) if p["bundesland"] else False
    location_bonus = 1 if (loc_match or bl_match) else 0

    # BUGFIX (9): ein reiner Ortstreffer darf einen klaren Domänen-Mismatch
    # nicht überschreiben. Wenn die Query ein Domänen-Signal hat, aber keine
    # Domäne mit dem Job teilt, wird der location_bonus unterdrückt --
    # unabhängig davon, wie stark der textliche Overlap sonst ausfällt.
    if query_domains and not shared_domains:
        location_bonus = 0

    # BUGFIX (1): negierte Standorte dürfen keinen Bonus geben, sondern
    # werten stattdessen ab, wenn der Job trotzdem an diesem (negierten) Ort
    # liegt.
    neg_loc_match = bool(qinfo.get("negated_orte") & {p["ort"].lower()}) if p["ort"] else False
    neg_bl_match  = bool(qinfo.get("negated_bundeslaender") & {p["bundesland"].lower()}) if p["bundesland"] else False
    if neg_loc_match or neg_bl_match:
        location_bonus = 0
        weighted_overlap *= 0.5

    # Scoring mit erhöhten Schwellwerten für bessere Präzision
    if weighted_overlap >= WEIGHTED_OVERLAP_SCORE_2:
        score = 2
    elif weighted_overlap >= WEIGHTED_OVERLAP_SCORE_1:
        score = 1
    else:
        score = 0

    # Wenn eine Query eine klare Domäne hat, aber der Job keine passende Domäne
    # signalisiert, lassen wir ihn nicht in die hohe Relevanz rutschen.
    # BUGFIX (8a): nutzt jetzt capped_keyword_overlap statt keyword_overlap.
    if query_domains and not shared_domains and score > 0 and capped_keyword_overlap <= 2:
        score = max(score - 1, 0)

    # Standort-Bonus nur bei hoher textlicher Relevanz (score >= 1)
    if score >= 1 and location_bonus > 0:
        score = min(score + location_bonus, 3)

    # BUGFIX (2): harte Geo-Constraints (Umkreis-Angaben / "in der Nähe von
    # X", inkl. negierter Form) durchsetzen, sofern für Query und Job
    # auflösbare Koordinaten vorliegen.
    geo_constraints = qinfo.get("geo_constraints") or []
    if geo_constraints and geo_constraints_violated(p, geo_constraints):
        score = 0

    return score, keyword_overlap

# =====================================================
# QRELS GENERIEREN
# =====================================================

print(f"Berechne Qrels (Keyword-Heuristik, top-k={TOP_K_PER_QUERY}, "
      f"min-score={MIN_RELEVANCE_SCORE}, negatives={NEGATIVE_SAMPLES})...")

qrels = []
# Pro Query: wie viele relevante Dokumente (rel > 0) tatsächlich in den Qrels
# gelandet sind. Basis für die |R|-Statistik im SUMMARY -- die entscheidende
# Zahl, um zu beurteilen, ob ein Recall@k-Wert überhaupt aussagekräftig ist.
relevant_counts = {}
capped_queries = []
fallback_queries = []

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
    #
    # BUGFIX (4c): vorher griff dieser Fallback NUR, wenn `qinfo["domains"]`
    # nicht leer war (`if not scored and qinfo.get("domains")`). Für Queries,
    # bei denen `detect_domains()` trotz BUGFIX (4a)/(4b) weiterhin keine
    # Domäne erkennt (z.B. neue/unerwartete Berufsfelder), griff dadurch
    # auch die Rettungsleine nicht -- die Query blieb komplett ohne
    # `rel>0`-Eintrag. Als zusätzliches Sicherheitsnetz greift der Fallback
    # jetzt auch dann, wenn zwar keine Domäne, aber mindestens ein
    # Query-Keyword erkannt wurde: dann wird rein über Keyword-Overlap
    # (ohne Domänen-Bonus) gerankt. Das verhindert nicht jede Lücke in
    # DOMAIN_KEYWORDS, stellt aber sicher, dass eine Query nur dann ganz
    # ohne Qrels bleibt, wenn wirklich gar kein inhaltliches Signal
    # extrahiert werden konnte.
    if not scored and (qinfo.get("domains") or qinfo.get("keywords")):
        fallback_queries.append(qid)
        geo_constraints = qinfo.get("geo_constraints") or []
        fallback = []
        for p in processed:
            # BUGFIX (2): harte Geo-Constraints auch im Fallback-Pfad
            # durchsetzen, sonst würde eine negierte/geo-eingeschränkte
            # Query über den Fallback trotzdem ausgeschlossene Jobs matchen.
            if geo_constraints and geo_constraints_violated(p, geo_constraints):
                continue

            shared_domains = qinfo["domains"] & p.get("domains", set())
            shared_keywords = qinfo["keywords"] & p["job_kw_set"]
            keyword_overlap = len(shared_keywords)

            # Ohne Domänen-Match brauchen wir einen Mindest-Keyword-Overlap,
            # damit der Fallback nicht durch reines Rauschen (z.B. 1
            # generisches Wort) triggert.
            if not shared_domains and keyword_overlap < 2:
                continue
            if not shared_domains and not qinfo.get("domains"):
                # Keine Domäne überhaupt erkannt (BUGFIX 4c-Fall) -- hier
                # etwas strenger sein, da uns das Domänen-Signal komplett fehlt.
                if keyword_overlap < 2:
                    continue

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

    # Diagnose: Wurde die Query durch TOP_K_PER_QUERY beschnitten? Für jede
    # solche Query ist |R| künstlich gedeckelt -- die Heuristik hätte mehr
    # relevante Jobs geliefert. Das ist genau der Fall, in dem der gemessene
    # Recall zu niedrig ausfällt, ohne dass die Pipeline schuld ist.
    if len(scored) > TOP_K_PER_QUERY:
        capped_queries.append((qid, len(scored)))

    selected = scored[:TOP_K_PER_QUERY]
    for docid, score, _overlap in selected:
        qrels.append((qid, docid, score))

    relevant_counts[qid] = len(selected)

    relevant_ids = {d for d, _, _ in scored}

    # Verbesserte Negative-Sampling: Vermeidet zu-ähnliche Jobs, die häufig
    # für mehrere Queries relevant sind (z.B. generische "Ausbildung 2026")
    # Diese würden das Modell verwirren ("warum ist das für q1 positiv, aber
    # für q5 negativ?"). Stattdessen bevorzugen wir echte False-Negatives,
    # die textlich einigermaßen passend wirken, aber nicht relevant sind.
    #
    # WICHTIG: Ausgeschlossen wird gegen `relevant_ids` (ALLE Jobs über der
    # Schwelle), nicht nur gegen die geschriebenen Top-k. Sonst würde ein Job,
    # den die Heuristik als relevant einstuft, der aber knapp aus den Top-k
    # gefallen ist, als Negativ-Beispiel mit rel=0 in die Qrels geschrieben --
    # ein aktiv falsches Label statt einer harmlosen Auslassung.
    negative_candidates = [
        p["_id"] for p in processed
        if p["_id"] not in relevant_ids
    ]

    # Gewichte negative Samples: Jobs, die auch seltene Keywords mit der Query
    # teilen, bekommen höhere Priorität als Sampling-Quelle (besseres Training)
    if negative_candidates:
        def similarity_to_query(docid):
            # PERFORMANCE: nutzt den BY_ID-Index statt eines linearen Scans
            # über `processed`. Als Sortier-Key wurde die alte Variante pro
            # Vergleich einmal ausgeführt -- bei größeren Kandidatenpools
            # (Folge des höheren TOP_K/NEGATIVE_SAMPLES) war das der mit
            # Abstand teuerste Teil des Skripts.
            return len(qinfo["keywords"] & BY_ID[docid]["job_kw_set"])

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
queries_without_hits = sorted(qid for qid, n in relevant_counts.items() if n == 0)

print(f"\n--- Ergebnis ---")
print(f"Stellen (Corpus):       {len(processed)}")
print(f"Queries (übernommen):   {len(queries)}")
print(f"Qrels-Einträge:         {len(qrels)}")
print(f"Ø Qrels/Query:          {avg_qrels:.1f}")
print(f"Queries ohne Treffer:   {len(queries_without_hits)}")
if queries_without_hits:
    print(f"  -> IDs: {', '.join(queries_without_hits)}")
if fallback_queries:
    print(f"Queries via Fallback:   {len(fallback_queries)} "
          f"({', '.join(sorted(fallback_queries))})")
print(f"Gespeichert in:         {OUTPUT_DIR}")

# ── |R|-Verteilung: die entscheidende Kennzahl für die Interpretation von ────
# Recall@k. Recall@k ist nach oben durch min(k, |R|) / |R| begrenzt. Ist der
# Median von |R| größer als der Evaluations-Cutoff, ist ein niedriger Recall
# KEINE Aussage über die Pipeline, sondern eine Eigenschaft der Qrels.
counts = sorted(relevant_counts.values())
if counts:
    print(f"\n--- |R|-Verteilung (relevante Docs pro Query) ---")
    print(f"Min / Median / Max:     {counts[0]} / {statistics.median(counts):.0f} / {counts[-1]}")
    print(f"Mittelwert:             {statistics.mean(counts):.1f}")
    for cutoff in (10, 20, 50, 100):
        # Theoretisch maximal erreichbarer Recall@cutoff, gemittelt über alle
        # Queries mit mindestens einem relevanten Dokument.
        nonzero = [c for c in counts if c > 0]
        if not nonzero:
            continue
        ceiling = statistics.mean(min(cutoff, c) / c for c in nonzero)
        print(f"Max. erreichbarer Recall@{cutoff:<4} {ceiling:.3f}")

if capped_queries:
    print(f"\nWARNUNG: {len(capped_queries)} Query(s) wurden durch --top-k "
          f"({TOP_K_PER_QUERY}) beschnitten -- die Heuristik hätte mehr "
          f"relevante Jobs geliefert. Für diese Queries ist |R| künstlich "
          f"gedeckelt:")
    for qid, n in sorted(capped_queries, key=lambda x: -x[1])[:10]:
        print(f"  {qid}: {n} Treffer -> auf {TOP_K_PER_QUERY} gekürzt")

SHOW_EXAMPLES = 5
print(f"\n--- Beispiel: Top-Treffer für die ersten {SHOW_EXAMPLES} Queries ---")
qrels_by_query = {}
for q, d, s in qrels:
    if s > 0:
        qrels_by_query.setdefault(q, []).append((d, s))

for qid in sorted(queries.keys())[:SHOW_EXAMPLES]:
    top = sorted(qrels_by_query.get(qid, []), key=lambda x: x[1], reverse=True)[:3]
    preview = queries[qid][:80].replace("\n", " ")
    print(f"  {qid} ({preview}...):")
    for docid, score in top:
        job = BY_ID[docid]
        print(f"      [{score}] {job['title']} ({job['ort'] or job['bundesland']})")