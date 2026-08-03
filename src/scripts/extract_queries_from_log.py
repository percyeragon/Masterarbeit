#!/usr/bin/env python3
"""
Extrahiert Suchanfragen aus einem Interamt-Stellensuche-Logfile und baut daraus
eine queries.jsonl im Format {"_id": ..., "text": ...} fuer
transform_dtag_to_beir.py.

Nur Zeilen mit nicht-leerem suchText werden beruecksichtigt (reine
Filter-only-Suchen ohne Freitext werden verworfen, da sie textlich kein
Signal fuer die Query-Keyword-/Domain-Erkennung liefern).

Nutzung:
    python3 extract_queries_from_log.py --input gesamt.log --output queries.jsonl
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

LOG_LINE_RE = re.compile(
    r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ DEBUG \S+ \[(\S+)\] '
    r'Stellensuche \[(.*?)\] -> (\d+) Treffer\s*$'
)
PARAM_RE = re.compile(r"(\w+)=('(?:[^']*)'|\S+?)(?:,\s|$)")

# =====================================================
# Enum -> lesbares Label (siehe transform_dtag_to_beir.py fuer die
# entsprechenden Gegenstuecke auf Job-/Corpus-Seite)
# =====================================================

DIENSTVERHAELTNIS_LABELS = {
    'ARBEITNEHMER': 'Angestellter',
    'BEAMTER': 'Beamter',
    'AUSBILDUNGPRAKTIKUMDUALES_STUDIUM': 'Ausbildung, Praktikum oder duales Studium',
    'RUHESTAND': 'Ruhestand',
}

LAUFBAHNGRUPPE_LABELS = {
    'EINFACHER_DIENST': 'einfacher Dienst',
    'MITTLERER_DIENST': 'mittlerer Dienst',
    'GEHOBENER_DIENST': 'gehobener Dienst',
    'HOEHERER_DIENST': 'höherer Dienst',
    'ERSTES_EINSTIEGSAMT_ERSTE_LAUFBAHNGRUPPE': 'erstes Einstiegsamt, erste Laufbahngruppe',
    'ZWEITES_EINSTIEGSAMT_ERSTE_LAUFBAHNGRUPPE': 'zweites Einstiegsamt, erste Laufbahngruppe',
    'ERSTES_EINSTIEGSAMT_ZWEITE_LAUFBAHNGRUPPE': 'erstes Einstiegsamt, zweite Laufbahngruppe',
    'ZWEITES_EINSTIEGSAMT_ZWEITE_LAUFBAHNGRUPPE': 'zweites Einstiegsamt, zweite Laufbahngruppe',
    'LAUFBAHNGRUPPE_EINS': 'Laufbahngruppe eins',
    'LAUFBAHNGRUPPE_ZWEI': 'Laufbahngruppe zwei',
    'ERSTE_QUALIFIKATIONS_EBENE': 'erste Qualifikationsebene',
    'ZWEITE_QUALIFIKATIONS_EBENE': 'zweite Qualifikationsebene',
    'DRITTE_QUALIFIKATIONS_EBENE': 'dritte Qualifikationsebene',
    'VIERTE_QUALIFIKATIONS_EBENE': 'vierte Qualifikationsebene',
    'GRUPPE_A_UEBERGREIFEND': 'Gruppe A, übergreifend',
    'GRUPPEN_B': 'Gruppe B',
}

QUALIFIKATION_LABELS = {
    'SCHUELER': 'Schulabschluss (Schüler)',
    'QUALIFIZIERENDER_HAUPT_BZW_MITTELSCHULABSCHLUSS': 'qualifizierender Haupt- bzw. Mittelschulabschluss',
    'MITTLERE_REIFEMSA': 'mittlere Reife',
    'MITTLERE_REIFEMSA__BERUFSAUSBILDUNG': 'mittlere Reife mit Berufsausbildung',
    'FACHHOCHSCHULREIFE': 'Fachhochschulreife',
    'ABITUR': 'Abitur',
    'BACHELOR': 'Bachelor',
    'MASTER': 'Master',
}

TEILZEIT_LABELS = {
    'VOLLZEIT': 'Vollzeit',
    'TEILZEIT': 'Teilzeit',
    'BEIDES_MOEGLICH': 'Vollzeit oder Teilzeit',
}

DIENSTORT_LABELS = {
    'HYBRID': 'hybrid',
    'HOME_OFFICE': 'Home-Office',
    'VOR_ORT': 'vor Ort',
}

AUSBILDUNGEN_LABELS = {
    'DUALES_STUDIUM': 'duales Studium',
    'PRAKTIKUM': 'Praktikum',
    'AUSZUBILDENDER': 'Ausbildung',
    'BEAMTENANWAERTER': 'Beamtenanwärter',
}

BESCHAEFTIGUNGSDAUER_LABELS = {
    'UNBEFRISTET': 'unbefristet',
    'BEFRISTET': 'befristet',
    'BEFRISTET_OPTION_UNBEFRISTET': 'befristet mit Übernahmeoption',
}

# Grobe Zuordnung von 2-stelligem PLZ-Praefix zur naechstgelegenen Grossstadt.
# Approximation ueber die deutschen PLZ-Leitzonen (01-99), KEINE echte
# Geocodierung. Fuer Ballungsraeume brauchbar, bei laendlichen PLZ ungenau.
# Bei Bedarf durch eine echte PLZ->Ort-Zuordnung ersetzen (z.B. pgeocode mit
# lokalem GeoNames-Datensatz, falls Netzwerkzugriff verfuegbar ist).
PLZ_PREFIX_CITY = {
    '01': 'Dresden', '02': 'Bautzen', '03': 'Cottbus', '04': 'Leipzig',
    '06': 'Halle', '07': 'Gera', '08': 'Zwickau', '09': 'Chemnitz',
    '10': 'Berlin', '12': 'Berlin', '13': 'Berlin', '14': 'Berlin/Potsdam',
    '15': 'Frankfurt (Oder)', '16': 'Neuruppin', '17': 'Neubrandenburg',
    '18': 'Rostock', '19': 'Schwerin', '20': 'Hamburg', '21': 'Hamburg',
    '22': 'Hamburg', '23': 'Lübeck', '24': 'Kiel', '25': 'Itzehoe',
    '26': 'Oldenburg', '27': 'Bremerhaven', '28': 'Bremen', '29': 'Lüneburg',
    '30': 'Hannover', '31': 'Hildesheim', '32': 'Herford', '33': 'Bielefeld',
    '34': 'Kassel', '35': 'Gießen', '36': 'Fulda', '37': 'Göttingen',
    '38': 'Braunschweig', '39': 'Magdeburg', '40': 'Düsseldorf', '41': 'Mönchengladbach',
    '42': 'Wuppertal', '44': 'Dortmund', '45': 'Essen', '46': 'Oberhausen',
    '47': 'Duisburg', '48': 'Münster', '49': 'Osnabrück', '50': 'Köln',
    '51': 'Köln', '52': 'Aachen', '53': 'Bonn', '54': 'Trier',
    '55': 'Mainz', '56': 'Koblenz', '57': 'Siegen', '58': 'Hagen',
    '59': 'Hamm', '60': 'Frankfurt am Main', '61': 'Bad Homburg', '63': 'Offenbach',
    '64': 'Darmstadt', '65': 'Wiesbaden', '66': 'Saarbrücken', '67': 'Ludwigshafen',
    '68': 'Mannheim', '69': 'Heidelberg', '70': 'Stuttgart', '71': 'Ludwigsburg',
    '72': 'Tübingen', '73': 'Göppingen', '74': 'Heilbronn', '75': 'Pforzheim',
    '76': 'Karlsruhe', '77': 'Offenburg', '78': 'Villingen-Schwenningen', '79': 'Freiburg im Breisgau',
    '80': 'München', '81': 'München', '82': 'München', '83': 'Rosenheim',
    '84': 'Landshut', '85': 'München', '86': 'Augsburg', '87': 'Kempten',
    '88': 'Ravensburg', '89': 'Ulm', '90': 'Nürnberg', '91': 'Nürnberg',
    '92': 'Amberg', '93': 'Regensburg', '94': 'Passau', '95': 'Bayreuth',
    '96': 'Bamberg', '97': 'Würzburg', '98': 'Suhl', '99': 'Erfurt',
}


def plz_to_city(plz):
    return PLZ_PREFIX_CITY.get(plz[:2])


def multi_label(raw, mapping, joiner=' oder '):
    parts = raw.split('|')
    labels = [mapping.get(p, p.replace('_', ' ').lower()) for p in parts]
    return joiner.join(labels)


def cluster_to_text(raw):
    return raw.replace('_', ' ').lower().replace('|', ' oder ')


def parse_log(input_path):
    """Liest das Logfile und gibt eine Liste von Parameter-Dicts zurueck
    (eine pro geloggter Stellensuche-Zeile, id-basierte Jobdetail-Abrufe
    ausgeschlossen)."""
    rows = []
    with open(input_path, encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line.strip():
                continue
            m = LOG_LINE_RE.match(line)
            if not m:
                continue
            _ts, _thread, params_str, treffer = m.groups()
            if 'id=' in params_str:
                # Jobdetail-Abruf per konkreter Stellen-ID, keine Suche
                continue
            params = {}
            for pm in PARAM_RE.finditer(params_str):
                key, val = pm.groups()
                if val.startswith("'") and val.endswith("'"):
                    val = val[1:-1]
                params[key] = val
            params['treffer'] = int(treffer)
            rows.append(params)
    return rows


def build_text(row):
    parts = []

    such = (row.get('suchText') or '').strip()
    if such:
        parts.append(f'Ich suche nach "{such}".')

    if row.get('fachrichtungCluster'):
        parts.append(f"Fachrichtung: {cluster_to_text(row['fachrichtungCluster'])}.")

    if row.get('dienstverhaeltnisse'):
        parts.append(f"Beschäftigungsverhältnis: {multi_label(row['dienstverhaeltnisse'], DIENSTVERHAELTNIS_LABELS)}.")

    if row.get('ausbildungen'):
        parts.append(f"Gesucht: {multi_label(row['ausbildungen'], AUSBILDUNGEN_LABELS)}.")

    if row.get('laufbahnGruppe'):
        parts.append(f"Laufbahngruppe: {LAUFBAHNGRUPPE_LABELS.get(row['laufbahnGruppe'], row['laufbahnGruppe'])}.")

    qvon, qbis = row.get('qualifikationVon', ''), row.get('qualifikationBis', '')
    if qvon or qbis:
        von = QUALIFIKATION_LABELS.get(qvon, qvon)
        bis = QUALIFIKATION_LABELS.get(qbis, qbis)
        if von and bis and von != bis:
            parts.append(f"Qualifikation zwischen {von} und {bis}.")
        elif von or bis:
            parts.append(f"Qualifikation: {von or bis}.")

    bvon, bbis = row.get('besoldungVon', ''), row.get('besoldungBis', '')
    if bvon or bbis:
        if bvon and bbis:
            parts.append(f"Besoldungsgruppe von {bvon} bis {bbis}.")
        else:
            parts.append(f"Besoldungsgruppe {bvon or bbis}.")

    if row.get('teilzeit'):
        parts.append(f"Arbeitszeit: {TEILZEIT_LABELS.get(row['teilzeit'], row['teilzeit'])}.")

    if row.get('beschaeftigungsdauer'):
        parts.append(f"Beschäftigung: {BESCHAEFTIGUNGSDAUER_LABELS.get(row['beschaeftigungsdauer'], row['beschaeftigungsdauer'])}.")

    if row.get('dienstort'):
        parts.append(f"Arbeitsform: {multi_label(row['dienstort'], DIENSTORT_LABELS)}.")

    plz = (row.get('plz') or '').strip()
    entf = (row.get('maxEntfernung') or '').strip()
    if plz:
        city = plz_to_city(plz)
        if entf and entf != '1000km':
            if city:
                parts.append(f"Im Umkreis von {entf} um {city} (PLZ {plz}).")
            else:
                parts.append(f"Im Umkreis von {entf} um PLZ {plz}.")
        else:
            if city:
                parts.append(f"In der Nähe von {city} (PLZ {plz}).")
            else:
                parts.append(f"PLZ {plz}.")

    veroeff = (row.get('veroeffentlichtSeit') or '').strip()
    if veroeff and veroeff != '2000-01-01':
        parts.append(f"Veröffentlicht seit {veroeff}.")

    return ' '.join(parts)


def dedupe_key(row):
    """Eindeutige Kombination aus allen Suchparametern (ohne treffer)."""
    return tuple(sorted((k, v) for k, v in row.items() if k != 'treffer'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', required=True, help='Pfad zum Logfile (z.B. gesamt.log)')
    ap.add_argument('--output', required=True, help='Pfad zur Ausgabe-queries.jsonl')
    ap.add_argument(
        '--min-count', type=int, default=1,
        help='Mindestanzahl an Vorkommen im Log, damit eine Query-Kombination '
             'aufgenommen wird (Default: 1 = alle, auch einmalige)'
    )
    args = ap.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        sys.exit(f"FEHLER: Input-Datei nicht gefunden: {input_path}")

    print(f"Lese {input_path} ...")
    rows = parse_log(input_path)
    print(f"Such-Zeilen (ohne Jobdetail-Abrufe): {len(rows)}")

    # Nur Zeilen mit echtem Freitext (suchText nicht leer)
    with_text = [r for r in rows if (r.get('suchText') or '').strip()]
    print(f"Davon mit nicht-leerem suchText: {len(with_text)}")

    # Eindeutige Parameter-Kombinationen zaehlen
    counts = Counter(dedupe_key(r) for r in with_text)
    unique_rows = {}
    for r in with_text:
        unique_rows[dedupe_key(r)] = r

    kept = [(k, v) for k, v in unique_rows.items() if counts[k] >= args.min_count]
    kept.sort(key=lambda kv: -counts[kv[0]])
    print(f"Eindeutige Kombinationen (>= {args.min_count}x vorgekommen): {len(kept)}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for i, (key, row) in enumerate(kept, 1):
            qid = f"log_{i:05d}"
            text = build_text(row)
            f.write(json.dumps({'_id': qid, 'text': text}, ensure_ascii=False) + '\n')

    print(f"Geschrieben: {output_path} ({len(kept)} Queries)")


if __name__ == '__main__':
    main()