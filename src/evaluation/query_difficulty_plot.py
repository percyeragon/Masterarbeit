import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np


def plot_query_difficulty(
    csv_path="results/query_difficulty.csv",
    save_path="results/plots/query_difficulty.png"
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    df = pd.read_csv(csv_path)

    if "difficulty_score" not in df.columns:
        raise ValueError("CSV must contain 'difficulty_score'")

    # =========================
    # BINNING (IMPORTANT)
    # =========================
    bins = np.linspace(0, 1, 6)
    labels = ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]

    df["difficulty_bin"] = pd.cut(
        df["difficulty_score"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    counts = df["difficulty_bin"].value_counts().reindex(labels, fill_value=0)

    # =========================
    # PLOT
    # =========================
    plt.figure(figsize=(8, 5))

    bars = plt.bar(counts.index, counts.values, edgecolor="black")

    plt.title("Query Difficulty Distribution (Model-Independent)")
    plt.xlabel("Difficulty Score (binned)")
    plt.ylabel("Number of Queries")

    # labels
    for bar in bars:
        h = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.5,
            str(int(h)),
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved to {save_path}")