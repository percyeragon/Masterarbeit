import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =====================================================
# CONFIG
# =====================================================

OUTPUT_DIR = "results/plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================================
# FIGURE 1: OVERALL PERFORMANCE
# =====================================================

def plot_overall_performance(results_df):
    metrics = ["Recall@10", "MRR@10", "nDCG@10"]

    models = results_df["model"]

    x = np.arange(len(models))
    width = 0.25

    plt.figure(figsize=(10, 5))

    for i, metric in enumerate(metrics):
        plt.bar(x + i * width, results_df[metric], width, label=metric)

    plt.xticks(x + width, models, rotation=20)
    plt.title("Overall Model Performance")
    plt.ylabel("Score")
    plt.legend()

    path = os.path.join(OUTPUT_DIR, "fig1_overall_performance.png")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"[FIG1] saved → {path}")


# =====================================================
# FIGURE 2: ABLATION GAINS
# =====================================================

def plot_ablation(ablation_df):
    metrics = ["Recall Gain", "MRR Gain", "nDCG Gain"]
    models = ablation_df["model"]

    x = np.arange(len(models))
    width = 0.25

    plt.figure(figsize=(11, 5))

    for i, metric in enumerate(metrics):
        plt.bar(x + i * width, ablation_df[metric], width, label=metric)

    plt.xticks(x + width, models, rotation=20)
    plt.title("Ablation Study (Incremental Gains)")
    plt.ylabel("Gain over Baseline (Dense)")
    plt.legend()

    path = os.path.join(OUTPUT_DIR, "fig2_ablation.png")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"[FIG2] saved → {path}")


# =====================================================
# FIGURE 3: QUERY DIFFICULTY DISTRIBUTION
# =====================================================

def plot_difficulty_distribution(df):
    bins = np.linspace(0, 1, 6)
    labels = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]

    df["difficulty_bin"] = pd.cut(df["difficulty_score"], bins=bins, labels=labels)

    counts = df["difficulty_bin"].value_counts().reindex(labels, fill_value=0)

    plt.figure(figsize=(8, 5))
    plt.bar(counts.index, counts.values, edgecolor="black")

    plt.title("Query Difficulty Distribution")
    plt.xlabel("Difficulty Score")
    plt.ylabel("Number of Queries")

    path = os.path.join(OUTPUT_DIR, "fig3_difficulty_distribution.png")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"[FIG3] saved → {path}")


# =====================================================
# FIGURE 4: PERFORMANCE VS DIFFICULTY
# =====================================================

def plot_performance_vs_difficulty(perf_df, difficulty_df):
    merged = perf_df.merge(difficulty_df, on="query_id")

    bins = np.linspace(0, 1, 6)
    labels = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]

    merged["bin"] = pd.cut(merged["difficulty_score"], bins=bins, labels=labels)

    models = [c for c in perf_df.columns if c.endswith("_nDCG")]

    plt.figure(figsize=(10, 6))

    for m in models:
        grouped = merged.groupby("bin")[m].mean()
        plt.plot(labels, grouped.values, marker="o", label=m.replace("_nDCG", ""))

    plt.title("Performance vs Query Difficulty")
    plt.ylabel("nDCG@10")
    plt.xlabel("Difficulty")
    plt.legend()

    path = os.path.join(OUTPUT_DIR, "fig4_perf_vs_difficulty.png")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"[FIG4] saved → {path}")


# =====================================================
# FIGURE 5: KG IMPACT BY DIFFICULTY
# =====================================================

def plot_kg_impact(perf_df, difficulty_df):
    merged = perf_df.merge(difficulty_df, on="query_id")

    merged["kg_gain"] = merged["Hybrid-RRF+KG_nDCG"] - merged["Hybrid-RRF_nDCG"]

    bins = np.linspace(0, 1, 6)
    labels = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]

    merged["bin"] = pd.cut(merged["difficulty_score"], bins=bins, labels=labels)

    grouped = merged.groupby("bin")["kg_gain"].mean()

    plt.figure(figsize=(8, 5))
    plt.bar(grouped.index, grouped.values, edgecolor="black")

    plt.title("KG Contribution by Difficulty")
    plt.ylabel("Δ nDCG (KG gain)")
    plt.xlabel("Difficulty")

    path = os.path.join(OUTPUT_DIR, "fig5_kg_impact.png")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"[FIG5] saved → {path}")


# =====================================================
# FIGURE 6: MODEL COVERAGE (ERROR OVERLAP)
# =====================================================

def plot_model_coverage(error_df):
    models = [c for c in error_df.columns if c.endswith("_hit")]

    coverage = [error_df[m].sum() for m in models]
    labels = [m.replace("_hit", "") for m in models]

    plt.figure(figsize=(10, 5))
    plt.bar(labels, coverage, edgecolor="black")

    plt.title("Model Coverage (Solved Queries)")
    plt.ylabel("Number of Queries Solved")

    path = os.path.join(OUTPUT_DIR, "fig6_model_coverage.png")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"[FIG6] saved → {path}")


# =====================================================
# MASTER RUNNER
# =====================================================

def run_all_figures(results_df, ablation_df, difficulty_df, error_df):

    print("\n=== GENERATING MASTER EVALUATION FIGURES ===\n")

    plot_overall_performance(results_df)
    plot_ablation(ablation_df)
    plot_difficulty_distribution(difficulty_df)
    plot_model_coverage(error_df)

    print("\nNOTE: FIG4 + FIG5 require per-query scoring columns (see below).")

    print("\n=== DONE ===")