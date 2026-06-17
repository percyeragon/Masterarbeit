import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns


# =====================================================
# GROUPED BAR PLOT
# =====================================================
def plot_metrics(df, save_path="results/plots/results_grouped.png", sort_by="nDCG@10"):

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    metrics = ["Recall@10", "MRR@10", "nDCG@10"]

    df = df.sort_values(by=sort_by, ascending=False).reset_index(drop=True)

    models = df["model"].tolist()

    x = np.arange(len(models))
    width = 0.25

    plt.figure(figsize=(14, 6))

    for i, metric in enumerate(metrics):
        plt.bar(
            x + i * width,
            df[metric],
            width,
            label=metric
        )

    plt.xticks(x + width, models, rotation=45, ha="right")
    plt.ylabel("Score")
    plt.title("Retrieval Model Comparison")
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved grouped bar chart to {save_path}")


# =====================================================
# DELTA PLOT (KG / QE IMPACT)
# =====================================================
def plot_delta_effects(df, save_path="results/plots/results_delta.png"):

    import os
    import numpy as np
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # =========================
    # helper: parse model name
    # =========================
    def parse(model):
        return {
            "base": model.replace("+kg", "").replace("+qe", "").replace("+ce", ""),
            "kg": "+kg" in model,
            "qe": "+qe" in model,
        }

    df = df.copy()
    parsed = df["model"].apply(parse).apply(pd.Series)

    df = pd.concat([df, parsed], axis=1)

    # =========================
    # base models
    # =========================
    base_df = df[df["kg"] == False]
    base_df = base_df[base_df["qe"] == False]

    kg_df = df[df["kg"] == True]
    qe_df = df[df["qe"] == True]

    # =========================
    # aggregate by base model
    # =========================
    base = base_df.groupby("base")["nDCG@10"].mean()
    kg = kg_df.groupby("base")["nDCG@10"].mean()
    qe = qe_df.groupby("base")["nDCG@10"].mean()

    # =========================
    # align safely
    # =========================
    common = base.index.intersection(kg.index).intersection(qe.index)

    base = base.loc[common]
    kg = kg.loc[common]
    qe = qe.loc[common]

    # =========================
    # deltas
    # =========================
    delta_kg = kg - base
    delta_qe = qe - base

    x = np.arange(len(common))

    # =========================
    # plot
    # =========================
    plt.figure(figsize=(12, 6))

    plt.bar(x - 0.2, delta_kg.values, width=0.4, label="KG gain")
    plt.bar(x + 0.2, delta_qe.values, width=0.4, label="QE gain")

    plt.axhline(0, color="black", linewidth=1)

    plt.xticks(x, common, rotation=45, ha="right")
    plt.ylabel("Δ nDCG@10")
    plt.title("Component Impact: KG vs QE")
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved delta plot to {save_path}")
    
# =====================================================
# HEATMAP
# =====================================================
def plot_heatmap(df, save_path="results/plots/results_heatmap.png"):

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    heatmap_df = df.set_index("model")[["Recall@10", "MRR@10", "nDCG@10"]]

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        heatmap_df,
        annot=True,
        fmt=".3f",
        cmap="viridis"
    )

    plt.title("Retrieval Performance Heatmap")
    plt.xlabel("Metric")
    plt.ylabel("Model")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved heatmap to {save_path}")
