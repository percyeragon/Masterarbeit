import glob
import os
import re
from pathlib import Path
import textwrap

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


def _select_case_study_query_ids(before_results, after_results, metric=None, max_queries=2):
    shared_qids = sorted(set(before_results) & set(after_results))
    if not shared_qids:
        return []

    if metric is None:
        metric = next((key for key in after_results[shared_qids[0]].keys() if key.startswith("nDCG@")), None)
    if metric is None:
        metric = next((key for key in after_results[shared_qids[0]].keys() if re.match(r"^(Precision|Recall|F1|MRR|nDCG)@\d+$", key)), None)

    if metric is None:
        return shared_qids[:max_queries]

    scored = []
    for qid in shared_qids:
        before_value = float(before_results[qid].get(metric, 0.0))
        after_value = float(after_results[qid].get(metric, 0.0))
        scored.append((after_value - before_value, qid))

    scored.sort(reverse=True)
    return [qid for _, qid in scored[:max_queries]]


def _format_hit(hit):
    if not hit:
        return "-"

    parts = [f"{hit.get('rank', '?')}. {hit.get('doc_id', '-')}"]
    score = hit.get("score")
    if score is not None:
        parts.append(f"score={score:.4f}")

    title = hit.get("title") or ""
    if title:
        parts.append(textwrap.fill(title, width=42))

    if hit.get("relevant"):
        parts.append("relevant")

    return "\n".join(parts)


def plot_top_n_ranking(
    before_results,
    after_results,
    save_path="results/plots/case_study_top5.png",
    query_ids=None,
    metric=None,
    top_n=5,
    max_queries=2,
):
    """Render a compact before/after case-study table for one or two queries.

    before_results and after_results are expected to be dicts keyed by query_id,
    with normalized per-query entries as written by run_pipeline_grid.py.
    """

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if query_ids is None:
        query_ids = _select_case_study_query_ids(before_results, after_results, metric=metric, max_queries=max_queries)

    if not query_ids:
        raise ValueError("No shared query ids found for the case-study table")

    fig, axes = plt.subplots(len(query_ids), 1, figsize=(16, 4.3 * len(query_ids)))
    if len(query_ids) == 1:
        axes = [axes]

    for ax, qid in zip(axes, query_ids):
        before = before_results[qid]
        after = after_results[qid]
        query_text = after.get("original_query_text") or after.get("query_text") or before.get("query_text") or qid

        before_hits = before.get("top_hits", [])[:top_n]
        after_hits = after.get("top_hits", [])[:top_n]

        rows = []
        for rank in range(top_n):
            rows.append([
                str(rank + 1),
                _format_hit(before_hits[rank]) if rank < len(before_hits) else "-",
                _format_hit(after_hits[rank]) if rank < len(after_hits) else "-",
            ])

        table = ax.table(
            cellText=rows,
            colLabels=["Rank", "Vorher", "Nachher"],
            cellLoc="left",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        table.scale(1, 1.8)

        ax.set_title(f"Fallstudie {qid}: {query_text}", loc="left", fontsize=13, pad=16)
        ax.axis("off")

    fig.suptitle("Top-5-Treffern vorher/nachher", y=1.01, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Saved case-study table to {save_path}")
    return query_ids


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


PP_STAGE_PLOT_LABELS = {
    1: "1 Rechtschreibkorrektur",
    2: "2 Abkürzungen",
    3: "3 Behördensprache",
    4: "4 Schreibvarianten",
    5: "5 Komposita-Splitting",
}


def strip_pp_suffix(model_name: str) -> str:
    """Entfernt den Preprocessing-Stufen-Suffix aus einem Modell-Tag, um
    die Basiskonfiguration (Retriever + qe/kg/ce) zu erhalten. Vorher war
    das ein simples model.replace("+pp", ""); jetzt heißt der Suffix
    "+pp_<stage_label>" (z.B. "+pp_compound_splitting"), daher hier per
    Regex statt fixem String."""
    return re.sub(r"\+pp(_[A-Za-z0-9]+)?", "", model_name)


# Erklärtext je Abkürzungs-Code, der in einem Modell-Tag auftauchen kann
# (z.B. "bm25+qe+kg+ce+pp_compound_splitting"). Wird für die Legende unter
# den Heatmap-Plots genutzt, damit die kompakten Zeilen-Labels lesbar bleiben.
MODEL_TAG_LEGEND = {
    "bm25": "BM25 = lexikalische Suche (Okapi BM25)",
    "dense": "Dense = Embedding-basierte Suche",
    "rrf": "RRF = Reciprocal Rank Fusion (BM25 + Dense)",
    "alpha": "Alpha = gewichtete Score-Fusion (BM25 + Dense)",
    "xgb": "XGB = gelernte Fusion (XGBoost)",
    "qe": "QE = Query Expansion",
    "kg": "KG = Knowledge-Graph-Reranking",
    "ce": "CE = Cross-Encoder-Reranking",
    "pp": "PP = Preprocessing-Stufe (siehe Suffix-Name)",
}

# Feste Anzeigereihenfolge für die Legende, unabhängig davon, in welcher
# Reihenfolge die Codes in den Tags auftreten.
_MODEL_TAG_LEGEND_ORDER = ["bm25", "dense", "rrf", "alpha", "xgb", "qe", "kg", "ce", "pp"]


def _build_model_tag_legend(model_tags):
    """Ermittelt, welche Abkürzungs-Codes in den übergebenen Modell-Tags
    tatsächlich vorkommen, und baut daraus eine Legenden-Zeile, die nur die
    dort auch benutzten Codes erklärt (statt immer alle neun aufzulisten)."""
    used_codes = set()
    for tag in model_tags:
        for token in str(tag).split("+"):
            code = "pp" if token.startswith("pp_") else token
            if code in MODEL_TAG_LEGEND:
                used_codes.add(code)
    ordered = [code for code in _MODEL_TAG_LEGEND_ORDER if code in used_codes]
    return "   |   ".join(MODEL_TAG_LEGEND[code] for code in ordered)


# Anzeigeschreibweise je Code, wie sie auch in MODEL_TAG_LEGEND verwendet
# wird (Akronyme groß, "Dense"/"Alpha" nur am Anfang groß) -- für die
# Zeilen-Labels der Heatmap, damit sie zur Legende passen.
_MODEL_TAG_DISPLAY = {
    "bm25": "BM25",
    "dense": "Dense",
    "rrf": "RRF",
    "alpha": "Alpha",
    "xgb": "XGB",
    "qe": "QE",
    "kg": "KG",
    "ce": "CE",
}

# pp_<stage_name> -> lesbarer Stufenname ohne führende Ziffer, abgeleitet aus
# PP_STAGE_PLOT_LABELS (z.B. "compound_splitting" -> "Komposita-Splitting").
_PP_LABEL_TO_TEXT = {
    PP_STAGE_ORDER[stage]: PP_STAGE_PLOT_LABELS[stage].split(" ", 1)[1]
    for stage in range(1, len(PP_STAGE_ORDER))
}


def _format_model_tag_label(tag):
    """Baut aus einem rohen Modell-Tag (z.B. "bm25+qe+kg+pp_compound_splitting")
    ein Zeilen-Label in derselben Schreibweise wie die Legende
    (z.B. "BM25 + QE + KG + PP: Komposita-Splitting")."""
    parts = []
    for token in str(tag).split("+"):
        if token.startswith("pp_"):
            stage_name = token[len("pp_"):]
            parts.append(f"PP: {_PP_LABEL_TO_TEXT.get(stage_name, stage_name)}")
        else:
            parts.append(_MODEL_TAG_DISPLAY.get(token, token))
    return " + ".join(parts)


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
    title = "Retrieval Modell Vergleich"
    if total > len(models):
        title += f" (Top {len(models)} von {total}, sortiert nach {sort_by})"
    plt.title(title)
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved grouped bar chart to {save_path}")

def plot_metrics_heatmap(
    df,
    save_path="results/plots/metrics_heatmap.png",
    k=10,
    sort_by=None,
    annotate=None,
    max_annot_rows=150,
    show_legend=True,
):
    """Heatmap: alle Modell-Tags (Zeilen) x die fünf Standardmetriken (Spalten)
    für einen gegebenen k-Wert. Zeigt im Gegensatz zu plot_metrics() nicht nur
    Top-N, sondern alle Konfigurationen aus der grid_summary.csv, sortiert
    nach `sort_by` (Standard: nDCG@k).

    `annotate=None` (Standard) schreibt die Scores in jede Zelle und
    verkleinert dafür die Schrift mit wachsender Zeilenzahl; erst jenseits
    von `max_annot_rows` Modellen wird die Annotation automatisch abgeschaltet,
    weil sie sonst nicht mehr lesbar wäre. Explizit True/False erzwingt das
    Verhalten. `show_legend=True` schreibt eine Legenden-Zeile unter den Plot,
    die die im Datensatz tatsächlich vorkommenden Abkürzungen (bm25, qe, kg,
    ce, pp, ...) der Modell-Tags ausschreibt.
    """

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    metrics = build_metrics(k)
    missing = [col for col in metrics if col not in df.columns]
    if missing:
        raise ValueError(f"Missing metric columns for heatmap: {missing}")

    if sort_by is None:
        sort_by = f"nDCG@{k}"

    data = df.sort_values(by=sort_by, ascending=False).reset_index(drop=True)
    matrix = data.set_index("model")[metrics]

    if annotate is None:
        annotate = len(matrix) <= max_annot_rows

    # Je mehr Zeilen, desto kleiner muss die Annotation-Schrift werden, damit
    # die Scores noch in die Zellen passen.
    annot_fontsize = max(4.5, min(7.5, 260 / max(len(matrix), 1)))

    legend_text = _build_model_tag_legend(matrix.index) if show_legend else ""
    matrix.index = [_format_model_tag_label(tag) for tag in matrix.index]

    fig_height = max(4.0, 0.32 * len(matrix) + 1.8)
    if legend_text:
        fig_height += 0.6
    plt.figure(figsize=(11, fig_height))

    ax = sns.heatmap(
        matrix,
        annot=annotate,
        fmt=".3f",
        annot_kws={"size": annot_fontsize},
        cmap="viridis",
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": "Score"},
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title(
        f"Metrik-Heatmap aller Konfigurationen (k={k}, sortiert nach {sort_by})",
        loc="left",
        pad=14,
    )

    if legend_text:
        wrapped_legend = "\n".join(textwrap.wrap(legend_text, width=110))
        plt.gcf().text(
            0.01,
            0.005,
            wrapped_legend,
            ha="left",
            va="bottom",
            fontsize=8,
            color="#2f2f2f",
        )
        plt.tight_layout(rect=[0, 0.09, 1, 1])
    else:
        plt.tight_layout()

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved metrics heatmap to {save_path}")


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

    plt.xticks(x + width * 2, [labels.get(model, model.upper()) for model in grouped.index], rotation=0)
    plt.ylabel("Score")
    plt.title("Basis-Retriever Vergleich")
    plt.legend()

    ymax = grouped[metrics].max().max()
    plt.ylim(0, max(ymax * 1.12, ymax + 0.01))
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved base model comparison plot to {save_path}")


def plot_preprocessing_gain(
    df,
    save_path="results/plots/preprocessing_gain.png",
    k=10,
    model_order=None,
):
    """Plot the mean gain from preprocessing over the baseline stage."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    recall_col = f"Recall@{k}"
    ndcg_col = f"nDCG@{k}"
    required_cols = ["model", "pp_stage", "qe", "kg", "ce", recall_col, ndcg_col]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for preprocessing gain plot: {missing}")

    if model_order is None:
        model_order = ["bm25", "dense", "rrf", "alpha", "xgb"]

    data = df.copy()
    data["model"] = data["model"].astype(str)
    data["base_model"] = data["model"].str.lower().str.split("+").str[0]
    data = data[data["base_model"].isin(model_order)].copy()

    if data.empty:
        raise ValueError("No rows found for the requested base models")

    data["config_key"] = data[["base_model", "qe", "kg", "ce"]].astype(str).agg("|".join, axis=1)

    baseline = (
        data[data["pp_stage"] == 0][["config_key", recall_col, ndcg_col]]
        .rename(columns={recall_col: f"{recall_col}_baseline", ndcg_col: f"{ndcg_col}_baseline"})
    )

    if baseline.empty:
        raise ValueError("No baseline rows (pp_stage == 0) available for preprocessing gain plot")

    merged = data.merge(baseline, on="config_key", how="left")
    merged[f"{recall_col}_gain"] = merged[recall_col] - merged[f"{recall_col}_baseline"]
    merged[f"{ndcg_col}_gain"] = merged[ndcg_col] - merged[f"{ndcg_col}_baseline"]

    stage_data = merged[merged["pp_stage"].between(1, 5)].copy()
    if stage_data.empty:
        raise ValueError("No preprocessing stages 1..5 available for preprocessing gain plot")

    grouped = stage_data.groupby(["base_model", "pp_stage"], observed=True)[
        [f"{recall_col}_gain", f"{ndcg_col}_gain"]
    ].mean()

    labels = {
        "bm25": "BM25",
        "dense": "Dense",
        "rrf": "RRF",
        "alpha": "Alpha",
        "xgb": "XGB",
    }
    colors = {
        "bm25": "#4c78a8",
        "dense": "#f58518",
        "rrf": "#54a24b",
        "alpha": "#e45756",
        "xgb": "#72b7b2",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True)
    metric_specs = [
        (axes[0], recall_col, f"Δ{recall_col}"),
        (axes[1], ndcg_col, f"Δ{ndcg_col}"),
    ]

    x_values = np.arange(1, 6)
    x_labels = [PP_STAGE_PLOT_LABELS[stage] for stage in x_values]

    for ax, metric_col, y_label in metric_specs:
        for base_model in model_order:
            if base_model not in grouped.index.get_level_values(0):
                continue
            series = grouped.xs(base_model, level=0)[f"{metric_col}_gain"]
            series = series.reindex(x_values)
            ax.plot(
                x_values,
                series.values,
                marker="o",
                linewidth=2,
                color=colors.get(base_model),
                label=labels.get(base_model, base_model.upper()),
            )

        ax.axhline(0, color="#2f2f2f", linewidth=1, linestyle="--", alpha=0.6)
        ax.set_xticks(x_values)
        ax.set_xticklabels(x_labels, rotation=20, ha="right")
        ax.set_ylabel(y_label)
        ax.set_title(metric_col)
        ax.grid(True, axis="y", alpha=0.25)

    axes[0].legend(loc="best", frameon=True)
    fig.suptitle("Vorverarbeitung vs. Baseline", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Saved preprocessing gain plot to {save_path}")


def _bootstrap_p_value(samples, reference=0.0):
    """Compute a simple two-sided bootstrap p-value against a reference."""
    samples = np.asarray(samples, dtype=float)
    if samples.size == 0:
        raise ValueError("Bootstrap samples must not be empty")

    centered = samples - reference
    p_low = np.mean(centered <= 0)
    p_high = np.mean(centered >= 0)
    return float(min(1.0, 2.0 * min(p_low, p_high)))


def plot_bootstrap_distribution(
    bootstrap_samples,
    save_path="results/plots/bootstrap_distribution.png",
    title="Bootstrap-Verteilung",
    metric_label="ΔScore",
    p_value=None,
    reference=0.0,
):
    """Render a boxplot for a bootstrap distribution and annotate its p-value.

    The function is intended for a single bootstrap distribution, typically a
    distribution of score deltas against a baseline. If no p-value is passed,
    a simple two-sided bootstrap p-value against ``reference`` is computed.
    """

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    samples = np.asarray(list(bootstrap_samples), dtype=float)
    if samples.size == 0:
        raise ValueError("Bootstrap samples must not be empty")

    if p_value is None:
        p_value = _bootstrap_p_value(samples, reference=reference)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.boxplot(
        y=samples,
        ax=ax,
        color="#4c78a8",
        width=0.35,
        showfliers=False,
    )
    sns.stripplot(
        y=samples,
        ax=ax,
        color="#2f2f2f",
        alpha=0.25,
        size=3,
        jitter=0.12,
    )
    ax.axhline(reference, color="#2f2f2f", linewidth=1, linestyle="--", alpha=0.7)
    ax.set_xticks([])
    ax.set_ylabel(metric_label)
    ax.set_title(title)

    y_min, y_max = ax.get_ylim()
    y_pad = (y_max - y_min) * 0.06 if y_max > y_min else 0.1
    ax.text(
        0,
        y_max - y_pad,
        f"p = {p_value:.3g}",
        ha="center",
        va="top",
        fontsize=11,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#2f2f2f"},
    )

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Saved bootstrap distribution plot to {save_path}")


def plot_win_loss_distribution(
    win,
    tie,
    loss,
    save_path="results/plots/win_loss_distribution.png",
    title="Win/Loss pro Query",
):
    """Render a single horizontal stacked bar showing the win/tie/loss split
    of a configuration against a baseline, aggregated over all shared
    per-query scores (see significance_test.py for how the counts are
    derived)."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    total = win + tie + loss
    if total == 0:
        raise ValueError("win + tie + loss must not be zero")

    segments = [
        ("Win", win, "#54a24b"),
        ("Tie", tie, "#b0b0b0"),
        ("Loss", loss, "#e45756"),
    ]

    fig, ax = plt.subplots(figsize=(8, 2.2))
    left = 0.0
    for label, count, color in segments:
        share = count / total
        ax.barh(0, share, left=left, color=color, edgecolor="white")
        if share > 0.04:
            ax.text(
                left + share / 2,
                0,
                f"{label}\n{count} ({share * 100:.1f}%)",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if label != "Tie" else "#2f2f2f",
            )
        left += share

    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Saved win/loss distribution plot to {save_path}")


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


    plot_preprocessing_gain(
        df,
        save_path=str(output_path / f"preprocessing_gain_k{k}.png"),
        k=k,
        model_order=["bm25", "dense", "rrf", "alpha", "xgb"],
    )
    plot_metrics_heatmap(
        df,
        save_path=str(output_path / f"metrics_heatmap_k{k}.png"),
        k=k,
    )

    print(f"[OK] Clean plot generated in {output_path}")