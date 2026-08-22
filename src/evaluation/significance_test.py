"""
Bootstrap-Signifikanztests und Win/Loss-Analyse pro Query gegen die
BM25-Baseline.

Löst das TODO in der Signifikanztests-Sektion der Arbeit: grid_summary.csv
enthält nur aggregierte Metriken je Konfiguration, für Bootstrap-Tests und
die Win/Loss-Verteilung pro Query werden die Pro-Query-JSONs benötigt, die
auch plot_grid_results.py einliest (results/components/{tag}__k{k}.json).

Für jede Konfiguration aus grid_summary.csv (außer der Baseline selbst)
wird gegen die Baseline (Standard: bm25) auf den gemeinsamen Query-IDs
berechnet:

- Paired Bootstrap-Test auf die mittlere Differenz der Zielmetrik
  (Standard: nDCG@10): B Resamples der Query-Menge mit Zurücklegen,
  95%-Konfidenzintervall und zweiseitiger p-Wert gegen die Nullhypothese
  "kein Unterschied zur Baseline".
- Win/Tie/Loss-Zählung pro Query.

Da damit viele Konfigurationen gleichzeitig getestet werden, wird zusätzlich
eine Benjamini-Hochberg-Korrektur der p-Werte ausgegeben.

Output:
- results/components/significance_tests.csv (volle Tabelle)
- results/components/significance_tests.tex (fertige LaTeX-Tabelle für die
  Arbeit, nur die -- nach BH-Korrektur -- signifikanten Konfigurationen)
- results/components/win_loss_<bestes_modell>_vs_<baseline>_k<k>.png

Nutzung:
    make significance-test
    # oder direkt:
    .env/bin/python -m src.evaluation.significance_test --results-dir results/components --k 10
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.plot_grid_results import load_per_query, metric_labels
from src.evaluation.plots import plot_win_loss_distribution


def paired_bootstrap_test(diffs, n_boot=5000, seed=17, alpha=0.05, chunk_size=500):
    """Paired bootstrap test for the mean of `diffs` against 0.

    Resamples the query set with replacement `n_boot` times, computes the
    mean difference for each resample, and derives a two-sided p-value plus
    a (1 - alpha) confidence interval from that distribution. Processed in
    chunks so the resampling index matrix stays bounded in memory even for
    large query sets (n_boot x n_queries floats would otherwise blow up).
    """
    rng = np.random.default_rng(seed)
    diffs = np.asarray(diffs, dtype=np.float64)
    n = diffs.size

    boot_means = np.empty(n_boot, dtype=np.float64)
    done = 0
    while done < n_boot:
        cur = min(chunk_size, n_boot - done)
        idx = rng.integers(0, n, size=(cur, n))
        boot_means[done:done + cur] = diffs[idx].mean(axis=1)
        done += cur

    observed = float(diffs.mean())
    ci_low, ci_high = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    p_low = np.mean(boot_means <= 0)
    p_high = np.mean(boot_means >= 0)
    p_value = float(min(1.0, 2 * min(p_low, p_high)))
    return observed, float(ci_low), float(ci_high), p_value


def win_loss_tie(baseline_results, other_results, metric, eps=1e-9):
    shared = sorted(set(baseline_results) & set(other_results))
    win = tie = loss = 0
    for qid in shared:
        b = baseline_results[qid].get(metric)
        o = other_results[qid].get(metric)
        if b is None or o is None:
            continue
        delta = o - b
        if delta > eps:
            win += 1
        elif delta < -eps:
            loss += 1
        else:
            tie += 1
    return win, tie, loss, win + tie + loss


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg FDR correction (no statsmodels dependency)."""
    p = np.asarray(p_values, dtype=np.float64)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty(n, dtype=np.float64)
    adjusted[order] = np.clip(ranked, 0, 1)
    return adjusted


def load_tag(result_dir, tag, k):
    safe = tag.replace("+", "_")
    path = result_dir / f"{safe}__k{k}.json"
    if not path.exists():
        return None
    return load_per_query(path, k)


def write_latex_table(df, metric, baseline, out_path, alpha, n_boot, top_n=10):
    """Write a compact highlights table: the top_n configurations with the
    largest significant improvement over the baseline. The full ranking
    (all configurations, significant or not) is in significance_tests.csv."""
    sig = df[df["significant"] & (df[f"mean_delta_{metric}"] > 0)].copy()
    sig = sig.sort_values(f"mean_delta_{metric}", ascending=False).head(top_n)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Konfiguration & $\Delta$ " + metric + r" & 95\%-KI & $p$ (BH-adj.) & Win/Tie/Loss \\",
        r"\midrule",
    ]
    for _, row in sig.iterrows():
        lines.append(
            f"{row['model']} & {row[f'mean_delta_{metric}']:+.4f} & "
            f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] & "
            f"{row['p_value_bh']:.3g} & "
            f"{int(row['win'])}/{int(row['tie'])}/{int(row['loss'])} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{Konfigurationen mit der größten statistisch signifikanten Verbesserung "
        rf"gegenüber der {baseline}-Baseline (paired Bootstrap-Test, $B={n_boot}$ Resamples, "
        rf"Benjamini-Hochberg-korrigiert, $\alpha={alpha}$). Vollständige Ergebnisse für alle "
        rf"getesteten Konfigurationen in significance\_tests.csv.}}",
        r"\label{tab:significance-tests}",
        r"\end{table}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results/components")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--metric", default=None, help="Metrik-Spalte, Standard: nDCG@{k}")
    parser.add_argument("--baseline", default="bm25")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--top-n", type=int, default=10, help="Zeilen in der LaTeX-Highlights-Tabelle")
    args = parser.parse_args()

    result_dir = Path(args.results_dir)
    metric = args.metric or metric_labels(args.k)["ndcg"]

    summary_path = result_dir / "grid_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} nicht gefunden - erst 'make grid' laufen lassen.")

    df = pd.read_csv(summary_path)
    df["model"] = df["model"].astype(str)

    baseline_results = load_tag(result_dir, args.baseline, args.k)
    if baseline_results is None:
        raise FileNotFoundError(
            f"Keine Pro-Query-Datei für Baseline '{args.baseline}' bei k={args.k} in {result_dir} gefunden."
        )

    rows = []
    for tag in df["model"]:
        if tag == args.baseline:
            continue
        other_results = load_tag(result_dir, tag, args.k)
        if other_results is None:
            print(f"[WARN] Keine Pro-Query-Datei für '{tag}' bei k={args.k}, übersprungen.")
            continue

        shared = sorted(set(baseline_results) & set(other_results))
        diffs = [
            other_results[q][metric] - baseline_results[q][metric]
            for q in shared
            if metric in baseline_results[q] and metric in other_results[q]
        ]
        if not diffs:
            continue

        mean_diff, ci_low, ci_high, p_value = paired_bootstrap_test(
            diffs, n_boot=args.n_boot, seed=args.seed, alpha=args.alpha
        )
        win, tie, loss, n_shared = win_loss_tie(baseline_results, other_results, metric)

        rows.append({
            "model": tag,
            "n_queries": n_shared,
            f"mean_delta_{metric}": mean_diff,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "p_value": p_value,
            "win": win,
            "tie": tie,
            "loss": loss,
            "win_pct": win / n_shared * 100,
            "loss_pct": loss / n_shared * 100,
        })

    if not rows:
        raise RuntimeError("Keine Konfiguration mit gemeinsamen Pro-Query-Daten zur Baseline gefunden.")

    results_df = pd.DataFrame(rows).sort_values(f"mean_delta_{metric}", ascending=False).reset_index(drop=True)
    results_df["p_value_bh"] = benjamini_hochberg(results_df["p_value"].to_numpy())
    results_df["significant"] = results_df["p_value_bh"] < args.alpha

    out_csv = result_dir / "significance_tests.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"[OK] Saved {out_csv}")

    pd.set_option("display.width", 160)
    print(results_df.to_string(index=False))

    out_tex = result_dir / "significance_tests.tex"
    write_latex_table(results_df, metric, args.baseline, out_tex, args.alpha, args.n_boot, top_n=args.top_n)
    print(f"[OK] Saved {out_tex}")

    best_row = results_df.iloc[0]
    best_tag = best_row["model"]
    best_results = load_tag(result_dir, best_tag, args.k)
    win, tie, loss, n_shared = win_loss_tie(baseline_results, best_results, metric)
    plot_path = result_dir / f"win_loss_{best_tag.replace('+', '_')}_vs_{args.baseline}_k{args.k}.png"
    plot_win_loss_distribution(
        win, tie, loss,
        save_path=str(plot_path),
        title=f"Win/Loss pro Query: {best_tag} vs. {args.baseline} ({metric})",
    )

    n_sig = int(results_df["significant"].sum())
    n_total = len(results_df)
    print(
        f"\n{n_sig}/{n_total} Konfigurationen signifikant unterschiedlich von "
        f"'{args.baseline}' (BH-adj. p < {args.alpha}, {metric})."
    )
    print(
        f"Bestes Modell: {best_tag}  Δ{metric}={best_row[f'mean_delta_{metric}']:+.4f}  "
        f"95%-KI=[{best_row['ci_low']:+.4f}, {best_row['ci_high']:+.4f}]  "
        f"p(BH)={best_row['p_value_bh']:.3g}  "
        f"Win/Tie/Loss={int(best_row['win'])}/{int(best_row['tie'])}/{int(best_row['loss'])} "
        f"({best_row['win_pct']:.1f}% / {best_row['loss_pct']:.1f}%)"
    )


if __name__ == "__main__":
    main()
