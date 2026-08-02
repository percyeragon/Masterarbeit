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
    plot_bootstrap_distribution,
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


def _bootstrap_samples_for_pair(before_results, after_results, metric):
    shared_qids = sorted(set(before_results) & set(after_results))
    samples = []
    for qid in shared_qids:
        before_value = before_results[qid].get(metric)
        after_value = after_results[qid].get(metric)
        if before_value is None or after_value is None:
            continue
        samples.append(float(after_value) - float(before_value))
    return samples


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
            per_query_by_tag[f"{tag}__k{args.k}"] = load_per_query(json_path, args.k)
        else:
            print(f"[WARN] Keine per-Query-Datei für '{tag}' bei k={args.k} gefunden ({json_path}), übersprungen.")

    # Bootstrap-Plot: bestes Modell gegen das stärkste Baseline-Modell.
    if per_query_by_tag:
        ranked = df.sort_values(ndcg_col, ascending=False)
        best_row = None
        baseline_row = None

        for _, row in ranked.iterrows():
            tag = row["model"]
            tag_key = f"{tag}__k{args.k}"
            if tag_key in per_query_by_tag and best_row is None:
                best_row = row
            if baseline_row is None and not bool(row.get("qe", False)) and not bool(row.get("kg", False)) and not bool(row.get("ce", False)) and int(row.get("pp_stage", 0)) == 0:
                baseline_row = row
            if best_row is not None and baseline_row is not None:
                break

        if best_row is not None and baseline_row is not None:
            best_tag = best_row["model"]
            baseline_tag = baseline_row["model"]
            best_key = f"{best_tag}__k{args.k}"
            baseline_key = f"{baseline_tag}__k{args.k}"

            if best_key in per_query_by_tag and baseline_key in per_query_by_tag:
                samples = _bootstrap_samples_for_pair(
                    per_query_by_tag[baseline_key],
                    per_query_by_tag[best_key],
                    ndcg_col,
                )
                if samples:
                    plot_bootstrap_distribution(
                        samples,
                        save_path=str(result_dir / f"bootstrap_distribution_k{args.k}.png"),
                        title=f"Bootstrap-Verteilung: {best_tag} vs. {baseline_tag}",
                        metric_label=f"Δ {ndcg_col}",
                        reference=0.0,
                    )
                else:
                    print("[WARN] Keine gemeinsamen Query-Werte für den Bootstrap-Plot gefunden.")
            else:
                print("[WARN] Bootstrap-Plot übersprungen, weil bestes oder Baseline-Per-Query-File fehlt.")
        else:
            print("[WARN] Bootstrap-Plot übersprungen, weil kein geeignetes Best-/Baseline-Paar gefunden wurde.")

    print("\n=== RESULTS ===")
    print(df.sort_values(ndcg_col, ascending=False))

    generate_clean_plot_suite(df, output_dir=str(result_dir), k=args.k)

    print("\nPlot regenerated.")


if __name__ == "__main__":
    main()