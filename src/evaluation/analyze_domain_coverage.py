"""
Analysiert, welche fachrichtung-/aufgabenbereich-Werte im Corpus häufig
vorkommen, aber von keinem DOMAIN_KEYWORDS-Bucket in
transform_dtag_to_beir.py abgedeckt werden.

Hintergrund: die manuelle qrel-eval-Stichprobe hat gezeigt, dass z.B.
"Gastronomie"/"Koch" komplett in DOMAIN_KEYWORDS fehlt -- dadurch matcht
jede Ausbildungsstelle am richtigen Ort unabhängig vom Fachgebiet
(q033: Koch-Query matchte Mechatroniker/Brandmeister/Leitungsbauer-Azubis).
Dieses Skript findet systematisch weitere solche Lücken, indem es prüft,
welche fachrichtung/aufgabenbereich-Werte im Corpus HÄUFIG sind, aber
keinem Domain-Bucket zugeordnet werden können.

Nutzt exakt dieselbe Matching-Logik wie relevance()/detect_domains() in
transform_dtag_to_beir.py (Wortgrenze an mindestens einem Ende, Ausnahme
für mehrdeutige Suffix-Marker wie "meister"), damit die Coverage-Prüfung
1:1 der tatsächlichen Scoring-Logik entspricht -- ein hier "abgedeckter"
Wert ist garantiert auch für relevance() abgedeckt, und umgekehrt.

Usage:
    python analyze_domain_coverage.py --corpus data/processed/jobs_interamt_expert/corpus.jsonl
    python analyze_domain_coverage.py --corpus ... --top 60
"""

import argparse
import json
import re
from collections import Counter

# =====================================================
# 1:1 KOPIE aus transform_dtag_to_beir.py
# =====================================================
# WICHTIG: wenn DOMAIN_KEYWORDS oder AMBIGUOUS_SUFFIX_MARKERS im
# Hauptskript geändert werden, muss diese Kopie synchron gehalten werden,
# sonst driftet die Coverage-Analyse von der tatsächlichen Scoring-Logik
# auseinander. Bei Bedarf könnte man das stattdessen direkt importieren
# (from src.evaluation.transform_dtag_to_beir import DOMAIN_KEYWORDS,
# AMBIGUOUS_SUFFIX_MARKERS), sofern das Modul ohne CLI-Argparse-Zwang
# importierbar ist.
DOMAIN_KEYWORDS = {
    "frontend": {"frontend", "ui", "ux", "javascript", "react", "angular", "vue", "typescript", "webentwick"},
    "backend": {"backend", "api", "database", "microservice", "node", "python", "fullstack",
                "entwickler", "programmierer", "softwareentwickler"},
    "devops": {"devops", "kubernetes", "docker", "ci", "cd", "jenkins", "infrastructure", "cloud"},
    "it_admin": {"systemadministr", "it-admin", "it dienst", "it-dienst", "netzwerk", "sicherheit", "firewall"},
    "design": {"designer", "design", "grafik", "kommunikations", "art director", "visuell", "branding"},
    "admin": {"sachbearbeiter", "verwaltung", "administration", "behörde"},
    "project": {"projekt", "projektmanagement", "koordination", "organisator", "organisierend", "prozess", "prozessorient", "softskills"},
    "handwerk": {"handwerk", "handwerker", "meister", "mechatroniker", "koch", "gärtner", "bauer"},
    "gesundheit_pflege": {"pflege", "sanitäter", "rettungsdienst", "krankenpfleger",
                          "notfallsanitäter", "gesundheits", "medizinisch"},
    "justiz_sicherheit": {"justizvollzug", "vollzugsdienst", "gefangene", "polizeidienst",
                          "justizvollzugsdienst"},
    "paedagogik": {"erzieher", "kindheitspädagog", "kita", "kindertagesstätte",
                   "sozialpädagog", "heilerziehung", "erziehung"},
}

AMBIGUOUS_SUFFIX_MARKERS = {"meister"}


def matched_domain(text_lower):
    """Gibt den Namen der ersten passenden Domäne zurück, oder None."""
    for domain, markers in DOMAIN_KEYWORDS.items():
        for marker in markers:
            escaped = re.escape(marker)
            if marker in AMBIGUOUS_SUFFIX_MARKERS:
                pattern = rf"\b{escaped}\b"
            else:
                pattern = rf"\b{escaped}|{escaped}\b"
            if re.search(pattern, text_lower):
                return domain
    return None


def analyze(counter, label, top_n):
    print(f"\n=== {label}: {len(counter)} distinkte Werte ===\n")

    uncovered = []
    covered_count = 0
    for val, count in counter.most_common():
        domain = matched_domain(val.lower())
        if domain is None:
            uncovered.append((val, count))
        else:
            covered_count += count

    total_docs = sum(counter.values())
    uncovered_docs = sum(c for _, c in uncovered)

    print(f"Nicht abgedeckt: {len(uncovered)} von {len(counter)} distinkten Werten")
    print(f"Docs betroffen:  {uncovered_docs} von {total_docs} "
          f"({100 * uncovered_docs / total_docs:.1f} %)\n")

    print(f"--- Top {top_n} unabgedeckte {label}-Werte (nach Häufigkeit) ---")
    for val, count in uncovered[:top_n]:
        print(f"  {count:5d}  {val}")

    return uncovered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, help="Pfad zu corpus.jsonl")
    parser.add_argument(
        "--top", type=int, default=40,
        help="Wie viele häufigste unabgedeckte Werte pro Feld anzeigen (Default: 40)"
    )
    args = parser.parse_args()

    fach_counter = Counter()
    bereich_counter = Counter()

    with open(args.corpus, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)

            fach = (rec.get("fachrichtung") or "").strip()
            if fach:
                fach_counter[fach] += 1

            bereich = rec.get("bereich") or []
            if isinstance(bereich, list):
                for b in bereich:
                    b = (b or "").strip()
                    if b:
                        bereich_counter[b] += 1

    uncovered_fach = analyze(fach_counter, "fachrichtung", args.top)
    uncovered_bereich = analyze(bereich_counter, "aufgabenbereich", args.top)

    print(f"\n=== Zusammenfassung ===")
    print(f"Unabgedeckte fachrichtung-Werte:      {len(uncovered_fach)}")
    print(f"Unabgedeckte aufgabenbereich-Werte:    {len(uncovered_bereich)}")
    print(
        "\nHinweis: 'unabgedeckt' heißt nur, dass detect_domains() dafür keine "
        "Domäne erkennt -- betroffene Jobs fallen dadurch bei relevance() aus "
        "der Domänen-Abwertung heraus (weder Bonus noch der 0.65x-Malus bei "
        "Mismatch greift). Das erklärt False-Positives wie in q033 (Koch/"
        "Gastronomie), wo Ausbildungsstellen jedes Fachgebiets am richtigen "
        "Ort als relevant durchrutschen."
    )


if __name__ == "__main__":
    main()