import matplotlib.pyplot as plt
import numpy as np
import os


def plot_metrics(df, save_path="results/plots/results_grouped.png"):

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # =========================
    # METRICS
    # =========================
    metrics = ["Recall@10", "MRR@10", "nDCG@10"]

    models = df["model"].tolist()

    x = np.arange(len(models))  # model positions
    width = 0.25

    plt.figure(figsize=(10, 5))

    # =========================
    # PLOT GROUPS
    # =========================
    for i, metric in enumerate(metrics):
        plt.bar(
            x + i * width,
            df[metric],
            width,
            label=metric
        )

    # =========================
    # FORMATTING
    # =========================
    plt.xticks(x + width, models)
    plt.ylabel("Score")
    plt.title("Retrieval Model Comparison (BM25 vs Dense vs Hybrid)")
    plt.legend()

    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved grouped bar chart to {save_path}")