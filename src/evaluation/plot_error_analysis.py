import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os


def plot_error_analysis(
    csv_path="results/error_analysis.csv",
    save_path="results/plots/error_analysis.png"
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    df = pd.read_csv(csv_path)

    # =========================
    # MODEL COLUMNS DYNAMICALLY DETECTED
    # =========================
    model_cols = [c for c in df.columns if c.endswith("_hit")]

    if not model_cols:
        raise ValueError("No *_hit columns found in CSV")

    model_names = [c.replace("_hit", "") for c in model_cols]
    scores = [df[c].mean() for c in model_cols]

    # =========================
    # SORT (optional but useful)
    # =========================
    sorted_pairs = sorted(zip(model_names, scores), key=lambda x: x[1], reverse=True)
    model_names, scores = zip(*sorted_pairs)

    # =========================
    # PLOT
    # =========================
    plt.figure(figsize=(8, 5))

    bars = plt.bar(model_names, scores)

    plt.ylim(0, 1.05)
    plt.ylabel("Hit Rate (Hit@10 / Recall proxy)")
    plt.title("Error Analysis: Model Success Rate per Query")

    # =========================
    # VALUE LABELS ON TOP
    # =========================
    for bar, score in zip(bars, scores):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{score:.2f}",
            ha="center",
            va="bottom"
        )

    plt.xticks(rotation=20)
    plt.tight_layout()

    # =========================
    # SAVE
    # =========================
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved error analysis plot to {save_path}")