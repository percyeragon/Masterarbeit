import glob
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def apply_clean_theme():
    """Style for publication-style plots."""
    plt.style.use("seaborn-v0_8-whitegrid")
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update({
        "axes.titleweight": "bold",
        "axes.titlesize": 14,
        "axes.labelsize": 11,
        "axes.edgecolor": "#2f2f2f",
        "axes.linewidth": 1.0,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 180,
    })


def clear_existing_plot_files(output_dirs):
    """Delete older plot artefacts before regenerating a clean suite."""
    for raw_dir in output_dirs:
        directory = Path(raw_dir)
        if not directory.exists():
            continue
        for pattern in ("*.png", "*.svg", "*.jpg", "*.jpeg"):
            for path in directory.glob(pattern):
                if path.is_file():
                    path.unlink()


apply_clean_theme()


def build_metrics(k=10):
    """Liefert die fünf Standard-Metrik-Spaltennamen für einen gegebenen
    k-Wert, z.B. build_metrics(100) -> ["Precision@100", ..., "nDCG@100"].
    Ersetzt die vorher hart auf @10 fixierte Konstante METRICS, weil
    grid_summary.csv jetzt mehrere k-Spaltengruppen gleichzeitig enthalten
    kann (run_pipeline_grid.py --k 10 100)."""
    return [
        f"Precision@{k}",
        f"Recall@{k}",
        f"F1@{k}",
        f"MRR@{k}",
        f"nDCG@{k}",
    ]


# Rückwärtskompatible Konstante (k=10) für Code, der weiterhin METRICS
# direkt importiert/verwendet.
METRICS = build_metrics(10)


# Reihenfolge der Preprocessing-Stufen, wie in run_pipeline_grid.py
# (PP_STAGE_LABELS) erzeugt. Muss synchron gehalten werden, falls sich
# die Pipeline-Reihenfolge dort ändert.
PP_STAGE_ORDER = [
    "baseline",
    "spelling_correction",
    "abbreviation_expansion",
    "behoerdensprache_expansion",
    "spelling_variant_normalization",
    "compound_splitting",
]


def strip_pp_suffix(model_name: str) -> str:
    """Entfernt den Preprocessing-Stufen-Suffix aus einem Modell-Tag, um
    die Basiskonfiguration (Retriever + qe/kg/ce) zu erhalten. Vorher war
    das ein simples model.replace("+pp", ""); jetzt heißt der Suffix
    "+pp_<stage_label>" (z.B. "+pp_compound_splitting"), daher hier per
    Regex statt fixem String."""
    return re.sub(r"\+pp(_[A-Za-z0-9]+)?", "", model_name)


# =====================================================
# GROUPED BAR PLOT
# =====================================================
def plot_metrics(df, save_path="results/plots/results_grouped.png", sort_by=None, k=10, top_n=15):
    """Gruppiertes Balkendiagramm der besten `top_n` Konfigurationen nach
    `sort_by` (Standard: nDCG@k). Bei Grid-Ergebnissen mit hunderten
    Kombinationen macht ein Balken pro Konfiguration die x-Achse unlesbar,
    deshalb wird hier auf die Top-N beschränkt statt alle zu zeichnen."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    metrics = build_metrics(k)
    if sort_by is None:
        sort_by = f"nDCG@{k}"

    total = len(df)
    df = df.sort_values(by=sort_by, ascending=False).head(top_n).reset_index(drop=True)

    models = df["model"].tolist()

    x = np.arange(len(models))
    width = 0.15

    plt.figure(figsize=(max(10, 0.6 * len(models) + 4), 6))

    for i, metric in enumerate(metrics):
        plt.bar(
            x + i * width,
            df[metric],
            width,
            label=metric
        )

    plt.xticks(x + width, models, rotation=45, ha="right")
    plt.ylabel("Score")
    title = "Retrieval Model Comparison"
    if total > len(models):
        title += f" (Top {len(models)} von {total}, sortiert nach {sort_by})"
    plt.title(title)
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved grouped bar chart to {save_path}")


def plot_base_model_comparison(
    df,
    save_path="results/plots/base_model_comparison.png",
    k=10,
    metric=None,
    model_order=None,
):
    """Plot a grouped comparison for the five base retriever families."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if metric is None:
        metric = f"nDCG@{k}"

    if model_order is None:
        model_order = ["bm25", "dense", "rrf", "alpha", "xgb"]

    metrics = [
        f"Precision@{k}",
        f"Recall@{k}",
        f"F1@{k}",
        f"MRR@{k}",
        f"nDCG@{k}",
    ]

    missing = [col for col in metrics if col not in df.columns]
    if missing:
        raise ValueError(f"Missing metric columns: {missing}")

    data = df.copy()
    data["model"] = data["model"].astype(str)
    data["base_model"] = data["model"].str.lower()

    base_df = data[data["base_model"].isin(model_order)].copy()
    if base_df.empty:
        raise ValueError("No rows found for the requested base models")

    grouped = (
        base_df.groupby("base_model", observed=True)[metrics]
        .mean()
        .reindex(model_order)
        .dropna(how="all")
    )

    if grouped.empty:
        raise ValueError("No plottable values found for the requested base models")

    labels = {
        "bm25": "BM25",
        "dense": "Dense",
        "rrf": "RRF",
        "alpha": "Alpha",
        "xgb": "XGB",
    }

    grouped = grouped.loc[[model for model in model_order if model in grouped.index]]
    x = np.arange(len(grouped))
    width = 0.16

    plt.figure(figsize=(11, 6))
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2"]

    for i, metric_name in enumerate(metrics):
        bars = plt.bar(
            x + i * width,
            grouped[metric_name].values,
            width,
            label=metric_name,
            color=colors[i],
            edgecolor="#2f2f2f",
        )

        if metric_name == metric:
            for bar in bars:
                height = bar.get_height()
                plt.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + max(0.001, height * 0.01),
                    f"{height:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

    plt.xticks(x + width * 2, [labels.get(model, model.upper()) for model in grouped.index], rotation=0)
    plt.ylabel("Score")
    plt.title("Base Model Comparison")
    plt.legend()

    ymax = grouped[metrics].max().max()
    plt.ylim(0, max(ymax * 1.12, ymax + 0.01))
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved base model comparison plot to {save_path}")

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
                strip_pp_suffix(model)  # ersetzt "+pp"-Substring-Replace,
                .replace("+kg", "")     # da der Suffix jetzt z.B.
                .replace("+qe", "")     # "+pp_compound_splitting" heißt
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
def plot_heatmap(df, save_path="results/plots/results_heatmap.png", k=10, top_n=20):
    """Heatmap der besten `top_n` Konfigurationen nach nDCG@k. Mit allen
    Grid-Zeilen (teils >200) wird die Heatmap sowohl in der Zeilenzahl als
    auch in den Zell-Annotationen unlesbar, daher hier auf die Top-N
    beschränkt (annot bleibt an, da die Werte bei dieser Größe noch lesbar
    sind)."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    metrics = build_metrics(k)
    total = len(df)
    top_df = df.sort_values(by=f"nDCG@{k}", ascending=False).head(top_n)
    heatmap_df = top_df.set_index("model")[metrics]

    plt.figure(figsize=(10, max(6, 0.4 * len(heatmap_df) + 2)))

    sns.heatmap(
        heatmap_df,
        annot=True,
        fmt=".3f",
        cmap="viridis"
    )

    title = "Retrieval Performance Heatmap"
    if total > len(heatmap_df):
        title += f" (Top {len(heatmap_df)} von {total} nach nDCG@{k})"
    plt.title(title)
    plt.xlabel("Metric")
    plt.ylabel("Model")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved heatmap to {save_path}")


def plot_radar(df, save_path="results/plots/results_radar.png", k=10, top_n=5):
    """Radar-Chart der besten `top_n` Konfigurationen nach nDCG@k.

    Die Metriken werden vorher min-max-normalisiert (über alle Zeilen von
    df, nicht nur die Top-N), weil MRR@k typischerweise deutlich höher
    liegt als Precision/Recall/F1/nDCG@k (andere Größenordnung) und auf
    einer gemeinsamen Rohwert-Achse die anderen Metriken visuell auf einen
    Punkt in der Mitte zusammenschrumpfen -- die Form des Radars wurde
    dadurch fast nur von MRR bestimmt. Normalisiert zeigt jede Achse, wo
    eine Konfiguration relativ zur besten/schlechtesten im Datensatz steht.
    """

    metrics = build_metrics(k)

    mins = df[metrics].min()
    ranges = (df[metrics].max() - mins).replace(0, 1)
    normalized = (df[metrics] - mins) / ranges

    best_idx = df.sort_values(f"nDCG@{k}", ascending=False).head(top_n).index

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

    for idx in best_idx:

        values = [
            normalized.loc[idx, m]
            for m in metrics
        ]

        values += values[:1]

        ax.plot(
            angles,
            values,
            label=df.loc[idx, "model"]
        )

    ax.set_ylim(0, 1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)

    plt.title(f"Top {len(best_idx)} Konfigurationen (Metriken min-max-normalisiert)", y=1.08)
    plt.legend(
        loc="upper left",
        bbox_to_anchor=(1.15, 1.0)
    )

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved radar chart to {save_path}")


def plot_component_importance(
    df,
    save_path="results/plots/component_importance.png",
    k=10
):

    metrics = build_metrics(k)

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
# HORIZONTALES RANKING (Top-N Modelle)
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
# METRIK-KORRELATIONSHEATMAP
# =====================================================
def plot_metric_correlation(
    df,
    save_path="results/plots/metric_correlation.png",
    k=10
):
    """Zeigt, wie stark die einzelnen Metriken über alle Modellkonfigurationen
    hinweg miteinander korrelieren (z.B. um Redundanz zwischen Precision/F1
    zu diskutieren)."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    metrics = build_metrics(k)
    corr = df[metrics].corr()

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
# PRECISION-RECALL TRADEOFF SCATTER
# =====================================================
def plot_precision_recall_scatter(
    df,
    size_metric=None,
    save_path="results/plots/precision_recall_scatter.png",
    k=10,
    label_top_n=6
):
    """Scatterplot Precision vs. Recall (für den gewählten k-Wert),
    Punktgröße kodiert eine dritte Metrik (Standard: nDCG@k). Nützlich um
    den klassischen Precision/Recall-Tradeoff zwischen Modellvarianten
    sichtbar zu machen.

    Beschriftet werden nur die `label_top_n` Punkte mit dem höchsten
    size_metric-Wert -- bei hunderten Grid-Konfigurationen überlagern sich
    sonst alle Modellnamen zu einer unlesbaren schwarzen Fläche."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    recall_col = f"Recall@{k}"
    precision_col = f"Precision@{k}"
    f1_col = f"F1@{k}"
    if size_metric is None:
        size_metric = f"nDCG@{k}"

    plt.figure(figsize=(9, 7.5))

    sizes = 200 * (df[size_metric] / df[size_metric].max())

    scatter = plt.scatter(
        df[recall_col],
        df[precision_col],
        s=sizes,
        c=df[f1_col],
        cmap="plasma",
        alpha=0.8,
        edgecolors="black",
        linewidths=0.5
    )

    # Top-Konfigurationen liegen in Recall/Precision oft fast übereinander
    # (near-duplicate Varianten), deshalb werden die Label-Offsets pro Punkt
    # gestaffelt statt alle am selben (4, 4)-Versatz zu platzieren -- sonst
    # überlagern sich gerade die interessantesten (besten) Labels am meisten.
    to_label = df.sort_values(size_metric, ascending=False).head(label_top_n)
    for i, (_, row) in enumerate(to_label.iterrows()):
        plt.annotate(
            row["model"],
            (row[recall_col], row[precision_col]),
            fontsize=8,
            xytext=(15, 30 + 16 * i),
            textcoords="offset points",
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.6),
        )

    cbar = plt.colorbar(scatter)
    cbar.set_label(f1_col)

    plt.xlabel(recall_col)
    plt.ylabel(precision_col)
    title = f"Precision-Recall-Tradeoff (Punktgröße = {size_metric})"
    if len(df) > len(to_label):
        title += f"\n(nur Top {len(to_label)} von {len(df)} beschriftet)"
    plt.title(title, pad=14)
    plt.subplots_adjust(top=0.82)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved precision/recall scatter to {save_path}")


# =====================================================
# METRIK-VERTEILUNG (BOXPLOT)
# =====================================================
def plot_metric_distribution(
    df,
    save_path="results/plots/metric_distribution.png",
    k=10
):
    """Boxplot der Verteilung aller Metriken über alle Modellkonfigurationen.
    Zeigt Streuung/Ausreißer, ergänzend zu den einzelnen Balkendiagrammen."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    metrics = build_metrics(k)

    melted = df[["model"] + metrics].melt(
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
# KUMULATIVER ABLATIONS-PLOT (BASE -> +QE -> +KG -> +QE+KG)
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
                strip_pp_suffix(model)  # s.o.: "+pp_<stage>" statt "+pp"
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
# PREPROCESSING (PP) GAIN — jetzt stufenweise statt An/Aus
# =====================================================
def plot_preprocessing_gain(df, metric="nDCG@10", save_path=None):
    """Zeigt den Verlauf der Metrik über die Preprocessing-Stufen
    (Baseline -> +Rechtschreibkorrektur -> ... -> vollständige Pipeline),
    gemittelt über alle qe/kg/ce-Kombinationen, als eine Linie pro
    Basis-Retriever (bm25/dense/rrf/alpha/xgb).

    Vorher zeigte diese Funktion nur ein einzelnes pp=True/False-Delta
    und konnte damit nicht darstellen, welcher der fünf Preprocessing-
    Schritte wie viel beiträgt. Erwartet dafür die Spalten "pp_stage"
    (int) und "pp_stage_label" (str) aus dem neuen run_pipeline_grid.py.

    Fällt auf das alte pp=True/False-Delta-Balkendiagramm zurück, falls
    eine ältere grid_summary.csv (nur boolesche "pp"-Spalte) übergeben
    wird.
    """

    if save_path is None:
        save_path = f"results/plots/pp_gain_{metric.replace('@', '_')}.png"

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if "pp_stage_label" in df.columns:
        tmp = df.copy()
        tmp["_base_no_pp"] = tmp["model"].apply(strip_pp_suffix)

        # Über alle qe/kg/ce-Kombinationen mitteln, damit maximal eine
        # Linie pro Basis-Retriever übrig bleibt (sonst 5 Retriever x bis
        # zu 8 Modifier-Kombinationen = bis zu 40 Linien).
        grouped = (
            tmp.groupby(["_base_no_pp", "pp_stage_label"])[metric]
            .mean()
            .reset_index()
        )

        stage_order = [
            s for s in PP_STAGE_ORDER
            if s in grouped["pp_stage_label"].unique()
        ]

        if not stage_order:
            print(
                "[WARN] Keine bekannten pp_stage_label-Werte gefunden, "
                "skipping preprocessing gain plot"
            )
            return

        plt.figure(figsize=(10, 6))

        for base, sub in grouped.groupby("_base_no_pp"):
            sub = sub.set_index("pp_stage_label").reindex(stage_order)
            plt.plot(
                stage_order,
                sub[metric].values,
                marker="o",
                label=base,
            )

        plt.xticks(rotation=30, ha="right")
        plt.ylabel(metric)
        plt.xlabel("Preprocessing-Stufe (kumulativ)")
        plt.title(f"Preprocessing-Zugewinn nach Stufe ({metric})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"[OK] Saved preprocessing gain plot to {save_path}")
        return

    # =========================
    # Fallback: altes boolesches pp-Format
    # =========================
    if "pp" not in df.columns:
        print(
            "[WARN] Weder 'pp_stage_label' noch 'pp'-Spalte gefunden, "
            "skipping preprocessing gain plot"
        )
        return

    df = df.copy()
    other_flags = [c for c in ["qe", "kg", "ce"] if c in df.columns]

    df["_base_no_pp"] = df["model"].apply(strip_pp_suffix)
    group_cols = ["_base_no_pp"] + other_flags

    pp_true = df[df["pp"] == True].set_index(group_cols)[metric]
    pp_false = df[df["pp"] == False].set_index(group_cols)[metric]

    common = pp_true.index.intersection(pp_false.index)

    if len(common) == 0:
        print(f"[WARN] No matching pp/no-pp pairs found for {metric}")
        return

    delta = pp_true.loc[common] - pp_false.loc[common]
    labels = [
        "+".join(str(v) for v in idx) if isinstance(idx, tuple) else str(idx)
        for idx in common
    ]

    x = np.arange(len(common))
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in delta.values]

    plt.figure(figsize=(12, 6))
    plt.bar(x, delta.values, color=colors)
    plt.axhline(0, color="black", linewidth=1)
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylabel(f"Δ {metric}")
    plt.title(f"Preprocessing-Zugewinn ({metric})")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved preprocessing gain plot to {save_path}")


# =====================================================
# PER-QUERY WIN/LOSS-VERTEILUNG
# =====================================================
def plot_win_loss_distribution(
    baseline_per_query,
    model_per_query,
    metric="nDCG@10",
    baseline_name="Baseline",
    model_name="Best Model",
    save_path="results/plots/win_loss_distribution.png",
):
    """Histogramm der Per-Query-Differenzen (model - baseline). Zeigt, auf
    wie vielen Queries die Pipeline tatsächlich gewinnt/verliert, statt nur
    den gemittelten Score zu vergleichen -- ein Modell kann im Mittel besser
    sein und trotzdem auf vielen Einzelqueries schlechter."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    common_qids = sorted(set(baseline_per_query) & set(model_per_query))

    if not common_qids:
        print("[WARN] No common query IDs between baseline and model per-query results")
        return

    diffs = np.sort(np.array([
        model_per_query[qid][metric] - baseline_per_query[qid][metric]
        for qid in common_qids
    ]))

    wins = int((diffs > 0).sum())
    losses = int((diffs < 0).sum())
    ties = int((diffs == 0).sum())

    colors = ["#d62728" if d < 0 else ("#7f7f7f" if d == 0 else "#2ca02c") for d in diffs]

    plt.figure(figsize=(10, 6))
    plt.bar(range(len(diffs)), diffs, color=colors)
    plt.axhline(0, color="black", linewidth=1)
    plt.xlabel("Queries (sortiert nach Δ)")
    plt.ylabel(f"Δ {metric} ({model_name} − {baseline_name})")
    plt.title(
        f"Per-Query Win/Loss: {model_name} vs. {baseline_name}\n"
        f"(Wins: {wins}, Losses: {losses}, Ties: {ties}, n={len(diffs)})"
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved win/loss distribution plot to {save_path}")


# =====================================================
# STATISTISCHE SIGNIFIKANZ (BOOTSTRAP)
# =====================================================
def plot_significance(
    baseline_per_query,
    model_per_query,
    metric="nDCG@10",
    baseline_name="Baseline",
    model_name="Best Model",
    n_bootstrap=10000,
    seed=42,
    save_path="results/plots/significance.png",
):
    """Bootstrap-Konfidenzintervall für die mittlere Per-Query-Differenz
    (model - baseline), plus paired t-test p-Wert falls scipy verfügbar.
    Beantwortet 'ist der Unterschied signifikant oder Rauschen?' -- die
    Mittelwerte allein zeigen das nicht."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    common_qids = sorted(set(baseline_per_query) & set(model_per_query))

    if not common_qids:
        print("[WARN] No common query IDs between baseline and model per-query results")
        return

    diffs = np.array([
        model_per_query[qid][metric] - baseline_per_query[qid][metric]
        for qid in common_qids
    ])

    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot_means = np.array([
        rng.choice(diffs, size=n, replace=True).mean()
        for _ in range(n_bootstrap)
    ])

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    mean_diff = diffs.mean()

    p_value = None
    try:
        from scipy import stats as scipy_stats
        _, p_value = scipy_stats.ttest_rel(
            [model_per_query[qid][metric] for qid in common_qids],
            [baseline_per_query[qid][metric] for qid in common_qids],
        )
    except ImportError:
        pass

    title = (
        f"Bootstrap-Verteilung der mittleren Δ{metric}\n"
        f"({model_name} vs. {baseline_name}, n_bootstrap={n_bootstrap})"
    )
    if p_value is not None:
        title += f"\npaired t-test p = {p_value:.4g}"

    plt.figure(figsize=(9, 6))
    plt.hist(boot_means, bins=50, color="#1f77b4", alpha=0.8)
    plt.axvline(mean_diff, color="black", linewidth=2, label=f"Mittelwert Δ = {mean_diff:.4f}")
    plt.axvline(ci_low, color="red", linestyle="--", linewidth=1.5, label=f"95%-CI [{ci_low:.4f}, {ci_high:.4f}]")
    plt.axvline(ci_high, color="red", linestyle="--", linewidth=1.5)
    plt.axvline(0, color="gray", linewidth=1)

    plt.title(title)
    plt.xlabel(f"Mittlere Δ{metric}")
    plt.ylabel("Häufigkeit (Bootstrap-Resamples)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved significance plot to {save_path}")


# =====================================================
# PARETO-PLOT (KOMPLEXITÄT VS. SCORE)
# =====================================================
def plot_pareto_complexity(
    df,
    metric="nDCG@10",
    component_cols=None,
    save_path="results/plots/pareto_complexity.png",
):
    """Anzahl aktiver Komponenten vs. Score, mit markierter Pareto-Front
    der nicht-dominierten Konfigurationen -- nützlich für die Diskussion,
    ab welchem Punkt zusätzliche Komplexität sich nicht mehr lohnt.

    Preprocessing zählt jetzt nicht mehr als einzelnes 0/1-Flag, sondern
    als "pp_stage" (0-5 aktive Preprocessing-Schritte), sofern die Spalte
    vorhanden ist -- die Komplexitätsachse spiegelt damit die tatsächliche
    Anzahl aktiver Komponenten wider statt nur "Preprocessing an/aus".
    Fällt auf die alte boolesche "pp"-Spalte zurück, falls "pp_stage"
    fehlt (ältere grid_summary.csv)."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plot_df = df.copy()

    if component_cols is None:
        modifier_cols = [c for c in ["qe", "kg", "ce"] if c in df.columns]

        if "pp_stage" in df.columns:
            if not modifier_cols:
                print("[WARN] No component flag columns found, skipping pareto plot")
                return
            plot_df["n_components"] = plot_df[modifier_cols].sum(axis=1) + plot_df["pp_stage"]
            component_cols = modifier_cols + ["pp_stage"]
        else:
            component_cols = [c for c in ["pp", "qe", "kg", "ce"] if c in df.columns]
            if not component_cols:
                print("[WARN] No component flag columns found, skipping pareto plot")
                return
            plot_df["n_components"] = plot_df[component_cols].sum(axis=1)
    else:
        plot_df["n_components"] = plot_df[component_cols].sum(axis=1)

    # Nur der beste Score pro Komplexitätsstufe zählt für die Front
    best_per_n = (
        plot_df.sort_values(metric, ascending=False)
        .groupby("n_components", as_index=False)
        .first()
    )

    front_rows = []
    best_so_far = -np.inf
    for _, row in best_per_n.sort_values("n_components").iterrows():
        if row[metric] > best_so_far:
            front_rows.append(row)
            best_so_far = row[metric]
    front_df = pd.DataFrame(front_rows)

    plt.figure(figsize=(9, 7))
    plt.scatter(
        plot_df["n_components"], plot_df[metric],
        color="#7f7f7f", alpha=0.5, label="Alle Konfigurationen"
    )
    plt.plot(
        front_df["n_components"], front_df[metric],
        color="#d62728", marker="o", linewidth=2, label="Pareto-Front"
    )

    for _, row in front_df.iterrows():
        plt.annotate(
            row["model"],
            (row["n_components"], row[metric]),
            fontsize=7, xytext=(4, 4), textcoords="offset points"
        )

    plt.xlabel(f"Anzahl aktiver Komponenten ({'/'.join(component_cols)})")
    plt.ylabel(metric)
    plt.title(f"Komplexität vs. {metric}: Pareto-Front")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved pareto complexity plot to {save_path}")

# =====================================================
# ALLE PLOTS AUF EINMAL ERZEUGEN
# =====================================================
def generate_all_plots(df, output_dir="results/plots", k=10):
    """Erzeugt alle verfügbaren Plots in einem Rutsch. `df` muss mindestens
    die Spalten `model` + build_metrics(k) enthalten; für die
    komponentenbezogenen Plots (`plot_component_importance`,
    `plot_delta_effects`, `plot_ablation_stacked`) werden zusätzlich
    boolesche Spalten `qe`, `kg`, `ce` bzw. Modellnamen mit
    `+qe`/`+kg`-Suffixen erwartet."""

    os.makedirs(output_dir, exist_ok=True)

    metrics = build_metrics(k)

    plot_metrics(df, save_path=f"{output_dir}/results_grouped.png", k=k)
    plot_heatmap(df, save_path=f"{output_dir}/results_heatmap.png", k=k)
    plot_radar(df, save_path=f"{output_dir}/results_radar.png", k=k)
    plot_top_n_ranking(
        df,
        metric=f"nDCG@{k}",
        save_path=f"{output_dir}/top10_nDCG_{k}.png",
    )
    plot_metric_correlation(df, save_path=f"{output_dir}/metric_correlation.png", k=k)
    plot_precision_recall_scatter(df, save_path=f"{output_dir}/precision_recall_scatter.png", k=k)
    plot_metric_distribution(df, save_path=f"{output_dir}/metric_distribution.png", k=k)

    for metric in metrics:
        plot_delta_effects(df, metric=metric, save_path=f"{output_dir}/delta_{metric.replace('@', '_')}.png")
        plot_ablation_stacked(df, metric=metric, save_path=f"{output_dir}/ablation_stacked_{metric.replace('@', '_')}.png")

    if "pp_stage_label" in df.columns or "pp" in df.columns:
        plot_preprocessing_gain(df, metric=f"nDCG@{k}", save_path=f"{output_dir}/pp_gain_nDCG_{k}.png")

    if all(c in df.columns for c in ["qe", "kg", "ce"]):
        plot_component_importance(df, save_path=f"{output_dir}/component_importance.png", k=k)

    print(f"[OK] All plots generated in {output_dir}")


def generate_clean_plot_suite(df, output_dir="results/plots", k=10, top_n=10):
    """Create the single cleaned-up comparison plot requested for the grid results."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    clear_existing_plot_files([output_path, Path("results/plots")])
    apply_clean_theme()

    ndcg_col = f"nDCG@{k}"

    plot_base_model_comparison(
        df,
        save_path=str(output_path / f"base_model_comparison_k{k}.png"),
        k=k,
        metric=ndcg_col,
        model_order=["bm25", "dense", "rrf", "alpha", "xgb"],
    )

    print(f"[OK] Clean plot generated in {output_path}")