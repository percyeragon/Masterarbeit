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

    metrics = [
        "Precision@10",
        "Recall@10",
        "F1@10",
        "MRR@10",
        "nDCG@10"
    ]

    df = df.sort_values(by=sort_by, ascending=False).reset_index(drop=True)

    models = df["model"].tolist()

    x = np.arange(len(models))
    width = 0.15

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
def plot_delta_effects(
    df,
    metric="nDCG@10",
    save_path=None
):

    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    if save_path is None:
        save_path = (
            f"results/plots/"
            f"delta_{metric.replace('@', '_')}.png"
        )

    os.makedirs(
        os.path.dirname(save_path),
        exist_ok=True
    )

    # =========================
    # helper: parse model name
    # =========================
    def parse(model):
        return {
            "base": (
                model
                .replace("+kg", "")
                .replace("+qe", "")
                .replace("+ce", "")
            ),
            "kg": "+kg" in model,
            "qe": "+qe" in model,
        }

    df = df.copy()

    parsed = (
        df["model"]
        .apply(parse)
        .apply(pd.Series)
    )

    df = pd.concat(
        [df, parsed],
        axis=1
    )

    # =========================
    # split models
    # =========================
    base_df = df[
        (df["kg"] == False)
        & (df["qe"] == False)
    ]

    kg_df = df[
        df["kg"] == True
    ]

    qe_df = df[
        df["qe"] == True
    ]

    # =========================
    # aggregate metric
    # =========================
    base = (
        base_df
        .groupby("base")[metric]
        .mean()
    )

    kg = (
        kg_df
        .groupby("base")[metric]
        .mean()
    )

    qe = (
        qe_df
        .groupby("base")[metric]
        .mean()
    )

    # =========================
    # align indexes safely
    # =========================
    common = (
        base.index
        .intersection(kg.index)
        .intersection(qe.index)
    )

    if len(common) == 0:
        print(
            f"[WARN] No common models found for {metric}"
        )
        return

    base = base.loc[common]
    kg = kg.loc[common]
    qe = qe.loc[common]

    # =========================
    # calculate gains
    # =========================
    delta_kg = kg - base
    delta_qe = qe - base

    x = np.arange(len(common))

    # =========================
    # plot
    # =========================
    plt.figure(figsize=(12, 6))

    plt.bar(
        x - 0.2,
        delta_kg.values,
        width=0.4,
        label="KG gain"
    )

    plt.bar(
        x + 0.2,
        delta_qe.values,
        width=0.4,
        label="QE gain"
    )

    plt.axhline(
        0,
        color="black",
        linewidth=1
    )

    plt.xticks(
        x,
        common,
        rotation=45,
        ha="right"
    )

    plt.ylabel(f"Δ {metric}")
    plt.title(
        f"Component Impact: KG vs QE ({metric})"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"[OK] Saved delta plot to {save_path}"
    )
    
# =====================================================
# HEATMAP
# =====================================================
def plot_heatmap(df, save_path="results/plots/results_heatmap.png"):

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    heatmap_df = df.set_index("model")[[
        "Precision@10",
        "Recall@10",
        "F1@10",
        "MRR@10",
        "nDCG@10"
    ]]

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

def plot_radar(df, save_path="results/plots/results_radar.png"):

    metrics = [
        "Precision@10",
        "Recall@10",
        "F1@10",
        "MRR@10",
        "nDCG@10"
    ]

    best = df.sort_values(
        "nDCG@10",
        ascending=False
    ).head(5)

    labels = metrics
    angles = np.linspace(
        0,
        2 * np.pi,
        len(labels),
        endpoint=False
    ).tolist()

    angles += angles[:1]

    fig, ax = plt.subplots(
        figsize=(8, 8),
        subplot_kw=dict(polar=True)
    )

    for _, row in best.iterrows():

        values = [
            row[m]
            for m in metrics
        ]

        values += values[:1]

        ax.plot(
            angles,
            values,
            label=row["model"]
        )

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)

    plt.legend(
        bbox_to_anchor=(1.2, 1.0)
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_component_importance(
    df,
    save_path="results/plots/component_importance.png"
):

    metrics = [
        "Precision@10",
        "Recall@10",
        "F1@10",
        "MRR@10",
        "nDCG@10"
    ]

    components = [
        "qe",
        "kg",
        "ce"
    ]

    data = []

    for comp in components:

        enabled = df[df[comp] == True]
        disabled = df[df[comp] == False]

        for metric in metrics:

            gain = (
                enabled[metric].mean()
                - disabled[metric].mean()
            )

            data.append([
                comp,
                metric,
                gain
            ])

    imp_df = pd.DataFrame(
        data,
        columns=[
            "component",
            "metric",
            "gain"
        ]
    )

    pivot = imp_df.pivot(
        index="component",
        columns="metric",
        values="gain"
    )

    plt.figure(figsize=(10, 5))

    sns.heatmap(
        pivot,
        annot=True,
        center=0,
        cmap="RdYlGn"
    )

    plt.title("Average Component Contribution")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()