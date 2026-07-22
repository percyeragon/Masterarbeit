"""
Diagnose-Script: Qrels-Zuordnung gegen Corpus pruefen.

Prueft drei mogliche Fehlerquellen bei einem BEIR-artigen Setup
(corpus.jsonl, queries.jsonl, qrels als TSV mit query-id / corpus-id / score):

  1. ID-Overlap:   Existieren die in den Qrels referenzierten Doc-IDs
                   ueberhaupt im aktuellen corpus.jsonl?
  2. Coverage:     Wie viele Queries haben ueberhaupt (noch) mindestens
                   einen gueltigen (im Corpus auffindbaren) Qrel?
  3. Stichproben:  Fuer n zufaellige Queries werden Query-Text + die Texte
                   der als relevant gelabelten Dokumente nebeneinander
                   ausgegeben, damit man von Auge pruefen kann, ob die
                   Zuordnung inhaltlich Sinn ergibt.

Anpassen: die drei Pfade unten (CORPUS_PATH, QUERIES_PATH, QRELS_PATH)
auf die tatsaechlichen Dateien in deinem Repo zeigen lassen.
Falls dein Qrels-Format abweicht (z.B. JSON statt TSV, andere Spalten-
namen), passe load_qrels() entsprechend an.
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
import argparse


def parse_args():
    p = argparse.ArgumentParser(description="Qrels-Diagnose: ID-Overlap und Stichproben gegen den Corpus")
    p.add_argument("--corpus", type=Path, default=Path("corpus.jsonl"))
    p.add_argument("--queries", type=Path, default=Path("queries.jsonl"))
    p.add_argument("--qrels", type=Path, default=Path("qrels/test.tsv"))
    p.add_argument("--n-samples", type=int, default=5)
    p.add_argument("--snippet-len", type=int, default=220)
    return p.parse_args()


def load_jsonl_by_id(path: Path, id_key: str = "_id") -> dict:
    items = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items[str(obj[id_key])] = obj
    return items


def load_qrels(path: Path) -> dict:
    """Erwartet TSV mit Header: query-id  corpus-id  score (BEIR-Standard).
    Passe diese Funktion an, falls dein Format abweicht."""
    qrels = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        f.readline()  # Header ueberspringen
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                parts = line.rstrip("\n").split(",")
            if len(parts) < 3:
                continue
            qid, doc_id, score = parts[0], parts[1], parts[2]
            try:
                score = float(score)
            except ValueError:
                continue
            qrels[str(qid)][str(doc_id)] = score
    return qrels


def main():
    args = parse_args()
    CORPUS_PATH, QUERIES_PATH, QRELS_PATH = args.corpus, args.queries, args.qrels
    N_SAMPLES, SNIPPET_LEN = args.n_samples, args.snippet_len
    for p in (CORPUS_PATH, QUERIES_PATH, QRELS_PATH):
        if not p.exists():
            print(f"FEHLER: Datei nicht gefunden: {p.resolve()}")
            print("-> Pfade oben im Script (CORPUS_PATH/QUERIES_PATH/QRELS_PATH) anpassen.")
            sys.exit(1)

    print("Lade Corpus, Queries und Qrels ...")
    corpus = load_jsonl_by_id(CORPUS_PATH, "_id")
    queries = load_jsonl_by_id(QUERIES_PATH, "_id")
    qrels = load_qrels(QRELS_PATH)

    corpus_ids = set(corpus.keys())

    all_qrel_doc_ids = set()
    for doc_map in qrels.values():
        all_qrel_doc_ids.update(doc_map.keys())

    # --- 1. ID-Overlap Corpus <-> Qrels ---------------------------------
    missing_doc_ids = all_qrel_doc_ids - corpus_ids
    print("\n=== 1. ID-Overlap: Qrels-Doc-IDs vs. corpus.jsonl ===")
    print(f"Qrels referenzieren {len(all_qrel_doc_ids)} distinkte Doc-IDs.")
    print(f"Davon NICHT im Corpus gefunden: {len(missing_doc_ids)} "
          f"({100 * len(missing_doc_ids) / max(1, len(all_qrel_doc_ids)):.1f} %)")
    if missing_doc_ids:
        print("Beispiele fehlender IDs:", list(missing_doc_ids)[:10])
        print(">>> Wenn dieser Wert > 0 % ist: sehr wahrscheinlich ein ID-Format-/"
              "Versions-Mismatch zwischen der Qrels-Erzeugung und dem aktuellen corpus.jsonl.")

    # --- 2. Query-Coverage ------------------------------------------------
    print("\n=== 2. Query-Coverage ===")
    qrel_query_ids = set(qrels.keys())
    queries_with_zero_valid_docs = []
    for qid, doc_map in qrels.items():
        valid = [d for d in doc_map if d in corpus_ids]
        if not valid:
            queries_with_zero_valid_docs.append(qid)

    missing_query_ids = qrel_query_ids - set(queries.keys())
    print(f"Queries in Qrels: {len(qrel_query_ids)}, davon nicht in queries.jsonl: {len(missing_query_ids)}")
    print(f"Queries, bei denen NACH ID-Filterung kein gueltiger Doc mehr uebrig bleibt: "
          f"{len(queries_with_zero_valid_docs)} von {len(qrel_query_ids)} "
          f"({100 * len(queries_with_zero_valid_docs) / max(1, len(qrel_query_ids)):.1f} %)")
    if queries_with_zero_valid_docs:
        print(">>> Diese Queries tragen aktuell mit Recall/Precision = 0 zur Metrik bei, "
              "unabhaengig davon wie gut der Retriever ist. Beispiele:",
              queries_with_zero_valid_docs[:10])

    # --- 3. Stichproben zum manuellen Pruefen ------------------------------
    print(f"\n=== 3. Stichproben ({N_SAMPLES} zufaellige Queries mit gueltigen Qrels) ===")
    candidates = [qid for qid in qrels if qid in queries and
                  any(d in corpus_ids for d in qrels[qid])]
    if not candidates:
        print("Keine Query mit gueltigen Qrels gefunden - siehe Punkt 1/2 oben.")
        return

    sample_qids = random.sample(candidates, min(N_SAMPLES, len(candidates)))
    for qid in sample_qids:
        q_text = queries[qid].get("text", "")
        print(f"\n--- Query {qid} ---")
        print(f"Query-Text: {q_text}")
        doc_map = qrels[qid]
        sorted_docs = sorted(
            [(d, s) for d, s in doc_map.items() if d in corpus_ids],
            key=lambda x: -x[1],
        )
        for doc_id, score in sorted_docs[:5]:
            doc = corpus[doc_id]
            snippet = (doc.get("text") or "")[:SNIPPET_LEN].replace("\n", " ")
            title = doc.get("title", "")
            print(f"  [rel={score}] doc={doc_id} title={title!r}")
            print(f"    text: {snippet}...")
        invalid = [d for d in doc_map if d not in corpus_ids]
        if invalid:
            print(f"  (!) {len(invalid)} als relevant gelabelte Doc-IDs fehlen im Corpus: {invalid[:5]}")

    print("\nManuell pruefen: Passt der Query-Text inhaltlich zu den ausgegebenen Doc-Snippets?")
    print("Wenn nicht -> Hinweis auf fehlerhafte Qrels-Generierung (z.B. Keyword-Overlap zu grosszuegig).")


if __name__ == "__main__":
    main()