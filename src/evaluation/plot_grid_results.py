"""
Plots ausschließlich aus bereits vorhandenen Grid-Ergebnissen neu erzeugen
(results/components/grid_summary.csv + die per-Query-JSONs), ohne die
komplette Retrieval-Pipeline erneut laufen zu lassen.

Nützlich, um beim Arbeiten an src/evaluation/plots.py schnell zu iterieren,
ohne jedes Mal alle Kombinationen aus run_pipeline_grid.py neu zu evaluieren.

Ablage: src/evaluation/plot_grid_results.py (Import-Pfade unten gehen davon
aus, dass das Skript neben run_pipeline_grid.py in src/evaluation/ liegt).

Angepasst an das neue run_pipeline_grid.py:
- grid_summary.csv hat jetzt Metrik-Spalten für JEDEN ausgewerteten k-Wert
  (z.B. sowohl "nDCG@10" als auch "nDCG@100" in derselben Zeile) statt nur
  "@10". Welcher k-Wert für die Plots verwendet wird, steuert --k.
- Preprocessing ist jetzt stufenweise (pp_stage 0..5, pp_stage_label) statt
  eines einzelnen "pp"-Booleans. Für Plot-Funktionen, die weiterhin ein
  simples pp-An/Aus erwarten, wird unten ein abgeleiteter "pp"-Boolean
  (pp_stage > 0) ergänzt.
- Die per-Query-JSONs heißen jetzt "{tag}__k{k}.json" statt "{tag}.json".
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluation.plots import (
    generate_clean_plot_suite,
)


def metric_labels(k: int):
    return {
        "precision": f"Precision@{k}",
        "recall": f"Recall@{k}",
        "f1": f"F1@{k}",
        "mrr": f"MRR@{k}",
        "ndcg": f"nDCG@{k}",
    }


def load_per_query(path: Path, k: int):
    """Lädt eine per-Query-JSON-Datei. Unterstützt sowohl das aktuelle
    {qid: {...}}-Format (nach dem normalize_per_query-Fix) als auch das
    alte Listen-Format (Liste von Dicts mit 'query_id'-Key), falls noch
    ältere Ergebnisse im Ordner liegen. k bestimmt beim alten Format, auf
    welche Metric-Labels umbenannt wird (altes Format kannte nur ein k)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        return data

    # Altes Format: Liste von Dicts mit kurzen Metric-Namen
    rename = metric_labels(k)
    return {
        item["query_id"]: {
            rename.get(key, key): value
            for key, value in item.items()
            if key != "query_id"
        }
        for item in data
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        default="results/components",
        help="Verzeichnis mit grid_summary.csv und den per-Query-JSONs "
             "(Standard: results/components, wie von run_pipeline_grid.py erzeugt).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Welcher k-Wert aus der grid_summary.csv für die Plots verwendet "
             "wird (die CSV kann mehrere k-Spalten gleichzeitig enthalten, "
             "z.B. nDCG@10 und nDCG@100 -- hier wird eine Metrik-Spaltengruppe "
             "ausgewählt). Muss zu einem beim run_pipeline_grid.py-Lauf "
             "übergebenen --k-Wert passen.",
    )
    args = parser.parse_args()

    result_dir = Path(args.results_dir)
    summary_path = result_dir / "grid_summary.csv"

    if not summary_path.exists():
        raise FileNotFoundError(
            f"{summary_path} nicht gefunden - erst 'make grid' laufen lassen, "
            "damit Grid-Ergebnisse existieren."
        )

    print(f"Loading {summary_path} ...")
    df = pd.read_csv(summary_path)
    df["model"] = df["model"].astype(str)

    M = metric_labels(args.k)
    ndcg_col = M["ndcg"]

    missing = [col for col in M.values() if col not in df.columns]
    if missing:
        raise ValueError(
            f"Spalten {missing} fehlen in {summary_path} für k={args.k}. "
            f"Verfügbare Spalten: {list(df.columns)}. War run_pipeline_grid.py "
            f"beim Erzeugen dieser CSV mit --k {args.k} unter den übergebenen "
            f"k-Werten?"
        )

    # Abgeleiteter pp-Boolean für Plot-Funktionen, die weiterhin ein
    # einfaches An/Aus statt der Stufen 0..5 erwarten.
    if "pp_stage" in df.columns and "pp" not in df.columns:
        df["pp"] = df["pp_stage"] > 0

    # per-Query-JSONs für jedes Modell laden (für Win/Loss & Signifikanz),
    # jetzt mit __k{k}-Suffix passend zum gewählten k.
    per_query_by_tag = {}
    for tag in df["model"]:
        safe = tag.replace("+", "_")
        json_path = result_dir / f"{safe}__k{args.k}.json"
        if json_path.exists():
            per_query_by_tag[tag] = load_per_query(json_path, args.k)
        else:
            print(f"[WARN] Keine per-Query-Datei für '{tag}' bei k={args.k} gefunden ({json_path}), übersprungen.")

    print("\n=== RESULTS ===")
    print(df.sort_values(ndcg_col, ascending=False))

    generate_clean_plot_suite(df, output_dir=result_dir, k=args.k, top_n=10)

    print("\nPlot regenerated.")


if __name__ == "__main__":
    main()