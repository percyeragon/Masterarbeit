import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os


def plot_error_analysis(csv_path="results/error_analysis.csv",
                        save_path="results/plots/error_analysis.png"):

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    df = pd.read_csv(csv_path)

    # =========================
    # AGGREGATION
    # =========================
    models = ["BM25_hit", "Dense_hit", "Hybrid_hit", "Hybrid+KG_hit"]

    scores = [
        df["BM25_hit"].mean(),
        df["Dense_hit"].mean(),
        df["Hybrid_hit"].mean(),
        df["Hybrid+KG_hit"].mean()
    ]

    # =========================
    # PLOT SETUP
    # =========================
    x = np.arange(len(models))
    width = 0.6

    plt.figure(figsize=(7, 5))

    plt.bar(models, scores)

    plt.ylim(0, 1)

    plt.ylabel("Hit Rate (Recall@10 proxy)")
    plt.title("Error Analysis: Model Success Rate per Query")

    # =========================
    # SAVE
    # =========================
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved error analysis plot to {save_path}")