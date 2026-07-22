"""
Plots ausschließlich aus bereits vorhandenen Grid-Ergebnissen neu erzeugen
(results/components/grid_summary.csv + die per-Query-JSONs), ohne die
komplette Retrieval-Pipeline erneut laufen zu lassen.

Nützlich, um beim Arbeiten an src/evaluation/plots.py schnell zu iterieren,
ohne jedes Mal alle Kombinationen aus run_pipeline_grid.py neu zu evaluieren.

Ablage: src/evaluation/plot_grid_results.py (Import-Pfade unten gehen davon
aus, dass das Skript neben run_pipeline_grid.py in src/evaluation/ liegt).
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluation.plots import (
    plot_metrics,
    plot_delta_effects,
    plot_heatmap,
    plot_radar,
    plot_component_importance,
    plot_top_n_ranking,
    plot_metric_correlation,
    plot_precision_recall_scatter,
    plot_metric_distribution,
    plot_ablation_stacked,
    plot_preprocessing_gain,
    plot_win_loss_distribution,
    plot_significance,
    plot_pareto_complexity,
)


def load_per_query(path: Path):
    """Lädt eine per-Query-JSON-Datei. Unterstützt sowohl das aktuelle
    {qid: {...}}-Format (nach dem normalize_per_query-Fix) als auch das
    alte Listen-Format (Liste von Dicts mit 'query_id'-Key), falls noch
    ältere Ergebnisse im Ordner liegen."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        return data

    # Altes Format: Liste von Dicts mit kurzen Metric-Namen
    rename = {
        "precision": "Precision@10",
        "recall": "Recall@10",
        "f1": "F1@10",
        "mrr": "MRR@10",
        "ndcg": "nDCG@10",
    }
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

    # per-Query-JSONs für jedes Modell laden (für Win/Loss & Signifikanz)
    per_query_by_tag = {}
    for tag in df["model"]:
        safe = tag.replace("+", "_")
        json_path = result_dir / f"{safe}.json"
        if json_path.exists():
            per_query_by_tag[tag] = load_per_query(json_path)
        else:
            print(f"[WARN] Keine per-Query-Datei für '{tag}' gefunden ({json_path}), übersprungen.")

    print("\n=== RESULTS ===")
    print(df.sort_values("nDCG@10", ascending=False))

    plot_metrics(df, save_path=str(result_dir / "grid_plot_grouped.png"))
    plot_delta_effects(df, save_path=str(result_dir / "grid_plot_delta.png"))
    plot_heatmap(df, save_path=str(result_dir / "grid_plot_heatmap.png"))
    plot_radar(df, save_path=str(result_dir / "grid_plot_radar.png"))
    plot_top_n_ranking(
        df, metric="nDCG@10", top_n=10,
        save_path=str(result_dir / "grid_plot_top10_ndcg.png"),
    )
    plot_metric_correlation(df, save_path=str(result_dir / "grid_plot_metric_correlation.png"))
    plot_precision_recall_scatter(df, save_path=str(result_dir / "grid_plot_precision_recall_scatter.png"))
    plot_metric_distribution(df, save_path=str(result_dir / "grid_plot_metric_distribution.png"))
    plot_component_importance(df, save_path=str(result_dir / "grid_plot_component_importance.png"))

    for metric in ["Precision@10", "Recall@10", "F1@10", "MRR@10", "nDCG@10"]:
        plot_ablation_stacked(
            df, metric=metric,
            save_path=str(result_dir / f"grid_plot_ablation_stacked_{metric.replace('@', '_')}.png"),
        )

    plot_preprocessing_gain(df, metric="nDCG@10", save_path=str(result_dir / "grid_plot_pp_gain.png"))
    plot_pareto_complexity(df, metric="nDCG@10", save_path=str(result_dir / "grid_plot_pareto.png"))

    baseline_tag = "bm25" if "bm25" in per_query_by_tag else df.sort_values("nDCG@10").iloc[0]["model"]
    best_tag = df.sort_values("nDCG@10", ascending=False).iloc[0]["model"]

    if baseline_tag in per_query_by_tag and best_tag in per_query_by_tag and baseline_tag != best_tag:
        plot_win_loss_distribution(
            baseline_per_query=per_query_by_tag[baseline_tag],
            model_per_query=per_query_by_tag[best_tag],
            metric="nDCG@10",
            baseline_name=baseline_tag,
            model_name=best_tag,
            save_path=str(result_dir / "grid_plot_win_loss.png"),
        )
        plot_significance(
            baseline_per_query=per_query_by_tag[baseline_tag],
            model_per_query=per_query_by_tag[best_tag],
            metric="nDCG@10",
            baseline_name=baseline_tag,
            model_name=best_tag,
            save_path=str(result_dir / "grid_plot_significance.png"),
        )
    else:
        print(
            "[WARN] Baseline oder bestes Modell nicht in per_query_by_tag gefunden — "
            "Win/Loss & Signifikanz übersprungen"
        )

    print("\nAll plots regenerated.")


if __name__ == "__main__":
    main()