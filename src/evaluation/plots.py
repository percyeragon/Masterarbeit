import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns


METRICS = [
    "Precision@10",
    "Recall@10",
    "F1@10",
    "MRR@10",
    "nDCG@10"
]


# =====================================================
# GROUPED BAR PLOT
# =====================================================
def plot_metrics(df, save_path="results/plots/results_grouped.png", sort_by="nDCG@10"):

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    metrics = METRICS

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

    # df kann bereits eigene kg/qe/base-Spalten enthalten (z.B. wenn der
    # Aufrufer diese Flags schon mitliefert, wie run_pipeline_grid.py es
    # tut) -- ohne dieses Drop würde pd.concat doppelte Spaltennamen
    # erzeugen und nachfolgende df["kg"]-Zugriffe würden mit
    # "cannot reindex on an axis with duplicate labels" abstürzen.
    df = df.drop(
        columns=[c for c in parsed.columns if c in df.columns]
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

    heatmap_df = df.set_index("model")[METRICS]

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

    metrics = METRICS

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

    print(f"[OK] Saved radar chart to {save_path}")


def plot_component_importance(
    df,
    save_path="results/plots/component_importance.png"
):

    metrics = METRICS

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

    print(f"[OK] Saved component importance heatmap to {save_path}")


# =====================================================
# NEU: HORIZONTALES RANKING (Top-N Modelle)
# =====================================================
def plot_top_n_ranking(
    df,
    metric="nDCG@10",
    top_n=10,
    save_path=None
):
    """Horizontales Balkendiagramm der Top-N Modelle für eine einzelne Metrik.
    Gut geeignet als kompakte 'Best model'-Abbildung im Ergebniskapitel."""

    if save_path is None:
        save_path = (
            f"results/plots/top{top_n}_{metric.replace('@', '_')}.png"
        )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    top_df = (
        df.sort_values(by=metric, ascending=False)
        .head(top_n)
        .iloc[::-1]  # kleinster oben -> größter unten für horizontalen Barplot
    )

    plt.figure(figsize=(10, 0.5 * len(top_df) + 2))

    bars = plt.barh(
        top_df["model"],
        top_df[metric],
        color=sns.color_palette("viridis", len(top_df))
    )

    for bar, value in zip(bars, top_df[metric]):
        plt.text(
            value,
            bar.get_y() + bar.get_height() / 2,
            f" {value:.3f}",
            va="center"
        )

    plt.xlabel(metric)
    plt.title(f"Top {top_n} Modelle nach {metric}")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved top-{top_n} ranking plot to {save_path}")


# =====================================================
# NEU: METRIK-KORRELATIONSHEATMAP
# =====================================================
def plot_metric_correlation(
    df,
    save_path="results/plots/metric_correlation.png"
):
    """Zeigt, wie stark die einzelnen Metriken über alle Modellkonfigurationen
    hinweg miteinander korrelieren (z.B. um Redundanz zwischen Precision/F1
    zu diskutieren)."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    corr = df[METRICS].corr()

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True
    )

    plt.title("Korrelation zwischen Evaluationsmetriken")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved metric correlation heatmap to {save_path}")


# =====================================================
# NEU: PRECISION-RECALL TRADEOFF SCATTER
# =====================================================
def plot_precision_recall_scatter(
    df,
    size_metric="nDCG@10",
    save_path="results/plots/precision_recall_scatter.png"
):
    """Scatterplot Precision@10 vs. Recall@10, Punktgröße kodiert eine dritte
    Metrik (Standard: nDCG@10). Nützlich um den klassischen
    Precision/Recall-Tradeoff zwischen Modellvarianten sichtbar zu machen."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(9, 7))

    sizes = 200 * (df[size_metric] / df[size_metric].max())

    scatter = plt.scatter(
        df["Recall@10"],
        df["Precision@10"],
        s=sizes,
        c=df["F1@10"],
        cmap="plasma",
        alpha=0.8,
        edgecolors="black",
        linewidths=0.5
    )

    for _, row in df.iterrows():
        plt.annotate(
            row["model"],
            (row["Recall@10"], row["Precision@10"]),
            fontsize=7,
            xytext=(4, 4),
            textcoords="offset points"
        )

    cbar = plt.colorbar(scatter)
    cbar.set_label("F1@10")

    plt.xlabel("Recall@10")
    plt.ylabel("Precision@10")
    plt.title(
        f"Precision-Recall-Tradeoff (Punktgröße = {size_metric})"
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved precision/recall scatter to {save_path}")


# =====================================================
# NEU: METRIK-VERTEILUNG (BOXPLOT)
# =====================================================
def plot_metric_distribution(
    df,
    save_path="results/plots/metric_distribution.png"
):
    """Boxplot der Verteilung aller Metriken über alle Modellkonfigurationen.
    Zeigt Streuung/Ausreißer, ergänzend zu den einzelnen Balkendiagrammen."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    melted = df[["model"] + METRICS].melt(
        id_vars="model",
        var_name="metric",
        value_name="score"
    )

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=melted,
        x="metric",
        y="score",
        palette="Set2"
    )

    sns.stripplot(
        data=melted,
        x="metric",
        y="score",
        color="black",
        alpha=0.4,
        size=3
    )

    plt.title("Verteilung der Metriken über alle Modellkonfigurationen")
    plt.ylabel("Score")
    plt.xlabel("")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved metric distribution boxplot to {save_path}")


# =====================================================
# NEU: KUMULATIVER ABLATIONS-PLOT (BASE -> +QE -> +KG -> +QE+KG)
# =====================================================
def plot_ablation_stacked(
    df,
    metric="nDCG@10",
    save_path=None
):
    """Zeigt für jedes Basismodell den schrittweisen Zugewinn durch QE und KG
    als gestapeltes Balkendiagramm (Base -> +QE -> +KG -> +QE+KG), sofern alle
    vier Varianten in df vorhanden sind."""

    if save_path is None:
        save_path = (
            f"results/plots/ablation_stacked_{metric.replace('@', '_')}.png"
        )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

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

    tmp = df.copy()
    parsed = tmp["model"].apply(parse).apply(pd.Series)
    # gleicher Fix wie in plot_delta_effects: vorhandene kg/qe/base-Spalten
    # vor dem concat entfernen, sonst "cannot reindex on an axis with
    # duplicate labels"
    tmp = tmp.drop(columns=[c for c in parsed.columns if c in tmp.columns])
    tmp = pd.concat([tmp, parsed], axis=1)

    bases = sorted(tmp["base"].unique())

    rows = []
    for base in bases:
        subset = tmp[tmp["base"] == base]

        def lookup(kg, qe):
            match = subset[(subset["kg"] == kg) & (subset["qe"] == qe)]
            return match[metric].mean() if len(match) else np.nan

        base_score = lookup(False, False)
        qe_score = lookup(False, True)
        kg_score = lookup(True, False)
        both_score = lookup(True, True)

        if np.isnan(base_score):
            continue

        rows.append({
            "base": base,
            "Base": base_score,
            "+QE gain": (qe_score - base_score) if not np.isnan(qe_score) else 0,
            "+KG gain": (kg_score - base_score) if not np.isnan(kg_score) else 0,
            "+QE+KG gain": (
                (both_score - base_score)
                - ((qe_score - base_score) if not np.isnan(qe_score) else 0)
                - ((kg_score - base_score) if not np.isnan(kg_score) else 0)
            ) if not np.isnan(both_score) else 0,
        })

    if not rows:
        print("[WARN] No base models found for ablation plot")
        return

    plot_df = pd.DataFrame(rows).set_index("base")

    plt.figure(figsize=(12, 6))

    bottom = np.zeros(len(plot_df))

    for col in ["Base", "+QE gain", "+KG gain", "+QE+KG gain"]:
        plt.bar(
            plot_df.index,
            plot_df[col],
            bottom=bottom,
            label=col
        )
        bottom += plot_df[col].values

    plt.xticks(rotation=45, ha="right")
    plt.ylabel(metric)
    plt.title(f"Kumulativer Komponenten-Zugewinn ({metric})")
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved stacked ablation plot to {save_path}")


# =====================================================
# ALLE PLOTS AUF EINMAL ERZEUGEN
# =====================================================
def generate_all_plots(df, output_dir="results/plots"):
    """Erzeugt alle verfügbaren Plots in einem Rutsch. `df` muss mindestens
    die Spalten `model` + METRICS enthalten; für die komponentenbezogenen
    Plots (`plot_component_importance`, `plot_delta_effects`,
    `plot_ablation_stacked`) werden zusätzlich boolesche Spalten `qe`, `kg`,
    `ce` bzw. Modellnamen mit `+qe`/`+kg`-Suffixen erwartet."""

    os.makedirs(output_dir, exist_ok=True)

    plot_metrics(df, save_path=f"{output_dir}/results_grouped.png")
    plot_heatmap(df, save_path=f"{output_dir}/results_heatmap.png")
    plot_radar(df, save_path=f"{output_dir}/results_radar.png")
    plot_top_n_ranking(df, save_path=None if output_dir == "results/plots" else f"{output_dir}/top10_nDCG_10.png")
    plot_metric_correlation(df, save_path=f"{output_dir}/metric_correlation.png")
    plot_precision_recall_scatter(df, save_path=f"{output_dir}/precision_recall_scatter.png")
    plot_metric_distribution(df, save_path=f"{output_dir}/metric_distribution.png")

    for metric in METRICS:
        plot_delta_effects(df, metric=metric, save_path=f"{output_dir}/delta_{metric.replace('@', '_')}.png")
        plot_ablation_stacked(df, metric=metric, save_path=f"{output_dir}/ablation_stacked_{metric.replace('@', '_')}.png")

    if all(c in df.columns for c in ["qe", "kg", "ce"]):
        plot_component_importance(df, save_path=f"{output_dir}/component_importance.png")

    print(f"[OK] All plots generated in {output_dir}")