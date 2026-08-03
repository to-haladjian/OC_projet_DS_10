# evaluation/compare_results.py
"""Before/after comparison of the two RAGAS evaluation rounds.

Reads evaluation/results_v1.csv (RAG only) and results_v2.csv (RAG + SQL
tool), then produces for the evaluation report:

- evaluation/comparison.csv          : mean scores per metric and per version
- evaluation/comparison_by_category.csv
- evaluation/comparison.md           : the two tables in markdown
- evaluation/figures/global_comparison.png    : grouped bars per metric
- evaluation/figures/category_comparison.png  : small multiples per metric

Usage:
    python evaluation/compare_results.py [--v1 PATH] [--v2 PATH]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Allow running as `python evaluation/compare_results.py`: the project root must
# be importable for the `utils` package (Pydantic threshold schema).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.models import ThresholdSet

EVAL_DIR = Path(__file__).parent
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
# out_of_scope holds legitimate refusals scored answer_relevancy=0 by RAGAS; it
# is kept in the per-category charts but excluded from the global means, so the
# headline figure is not dragged down by correct behaviour. Must match
# EXCLUDED_FROM_GLOBAL in scripts/evaluate_ragas.py.
EXCLUDED_FROM_GLOBAL = ("out_of_scope",)
METRIC_LABELS = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer relevancy",
    "context_precision": "Context precision",
    "context_recall": "Context recall",
}

# Chart chrome (validated palette: see dataviz references)
SERIES = {"v1 (RAG seul)": "#2a78d6", "v2 (RAG + SQL)": "#008300"}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
THRESHOLD_LABEL = "Seuil attendu"


def load_thresholds() -> ThresholdSet | None:
    """Load the performance expectations, if present."""
    path = EVAL_DIR / "thresholds.json"
    if not path.exists():
        return None
    return ThresholdSet.model_validate_json(path.read_text(encoding="utf-8"))


def _verdict_label(thresholds: ThresholdSet, metric: str, score: float) -> str:
    """PASS / FAIL / '-' when the metric carries no expectation."""
    verdict = thresholds.verdict(metric, score)
    return {True: "PASS", False: "FAIL"}.get(verdict, "-")


def load_results(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [m for m in METRICS if m not in df.columns]
    if missing:
        raise ValueError(f"{path} lacks metric columns: {missing}")
    return df


def style_axis(ax):
    """Recessive chart chrome: hairline grid, muted labels, no top/right spines."""
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    ax.set_ylim(0, 1.0)


def plot_global(means: pd.DataFrame, out: Path, thresholds: ThresholdSet | None = None) -> None:
    """Grouped bars: one group per metric, one bar per version."""
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    style_axis(ax)

    x = range(len(METRICS))
    width = 0.32
    for i, (label, color) in enumerate(SERIES.items()):
        if label not in means.index:
            continue
        values = [means.loc[label, m] for m in METRICS]
        offset = (i - 0.5) * (width + 0.04)  # 0.04 ~ the 2px gap between bars
        bars = ax.bar([xi + offset for xi in x], values, width=width,
                      color=color, label=label, zorder=2)
        for bar, v in zip(bars, values):
            ax.annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, v),
                        textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=8, color=INK)

    # Each metric has its own expected minimum: draw a short segment over each
    # group rather than one axhline across the whole chart.
    if thresholds:
        for xi, metric in zip(x, METRICS):
            expected = thresholds.global_.get(metric)
            if expected is None:
                continue
            ax.hlines(expected.min, xi - 0.42, xi + 0.42, colors=INK_MUTED,
                      linestyles="--", linewidth=1.2, zorder=3,
                      label=THRESHOLD_LABEL if xi == 0 else None)

    ax.set_xticks(list(x))
    ax.set_xticklabels([METRIC_LABELS[m] for m in METRICS], color=INK, fontsize=10)
    ax.set_ylabel("Score RAGAS moyen", color=INK_MUTED, fontsize=9)
    ax.set_title("Scores RAGAS moyens — avant/après intégration du Tool SQL",
                 color=INK, fontsize=12, pad=18)
    ax.text(0.5, 1.02, "moyennes hors catégorie out_of_scope", transform=ax.transAxes,
            ha="center", va="bottom", color=INK_MUTED, fontsize=8.5)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def plot_by_category(by_cat: dict[str, pd.DataFrame], out: Path,
                     thresholds: ThresholdSet | None = None) -> None:
    """Small multiples: one panel per metric, categories on the x axis."""
    categories = sorted({c for df in by_cat.values() for c in df.index})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURFACE)

    for ax, metric in zip(axes.flat, METRICS):
        style_axis(ax)
        x = range(len(categories))
        width = 0.32
        for i, (label, color) in enumerate(SERIES.items()):
            if label not in by_cat:
                continue
            values = [by_cat[label][metric].get(c, float("nan")) for c in categories]
            offset = (i - 0.5) * (width + 0.04)
            ax.bar([xi + offset for xi in x], values, width=width, color=color,
                   label=label, zorder=2)
        # One metric per panel, and each metric has its own expected minimum:
        # the shared legend stays generic and the value is annotated per panel,
        # otherwise the legend would suggest a single threshold for all four.
        if thresholds and (expected := thresholds.global_.get(metric)):
            ax.axhline(expected.min, color=INK_MUTED, linestyle="--", linewidth=1.2,
                       zorder=3, label=THRESHOLD_LABEL)
            ax.annotate(f"{expected.min:g}", (len(categories) - 0.45, expected.min),
                        textcoords="offset points", xytext=(2, 3),
                        fontsize=8, color=INK_MUTED)
        ax.set_xticks(list(x))
        ax.set_xticklabels(categories, color=INK, fontsize=8, rotation=20, ha="right")
        ax.set_title(METRIC_LABELS[metric], color=INK, fontsize=11)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower center",
               ncol=2, labelcolor=INK)
    fig.suptitle("Scores RAGAS par catégorie de question — v1 vs v2",
                 color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare RAGAS evaluation rounds v1 and v2")
    parser.add_argument("--v1", type=Path, default=EVAL_DIR / "results_v1.csv")
    parser.add_argument("--v2", type=Path, default=EVAL_DIR / "results_v2.csv")
    args = parser.parse_args()

    for path in (args.v1, args.v2):
        if not path.exists():
            print(f"ERROR: {path} not found. Run scripts/evaluate_ragas.py first "
                  f"(--no-sql-tool --tag v1, then --tag v2).", file=sys.stderr)
            return 1

    runs = {
        "v1 (RAG seul)": load_results(args.v1),
        "v2 (RAG + SQL)": load_results(args.v2),
    }

    # Global means per version, excluding out_of_scope (see EXCLUDED_FROM_GLOBAL)
    def global_mean(df: pd.DataFrame) -> pd.Series:
        return df[~df["category"].isin(EXCLUDED_FROM_GLOBAL)][METRICS].mean()

    means = pd.DataFrame({label: global_mean(df) for label, df in runs.items()}).T.round(3)
    means.to_csv(EVAL_DIR / "comparison.csv")

    # Per-category means per version (every category, including out_of_scope)
    by_cat = {label: df.groupby("category")[METRICS].mean().round(3) for label, df in runs.items()}
    stacked = pd.concat(by_cat, names=["version"])
    stacked.to_csv(EVAL_DIR / "comparison_by_category.csv")

    delta = (means.loc["v2 (RAG + SQL)"] - means.loc["v1 (RAG seul)"]).round(3)

    # Global table augmented with the expected minimum and the verdict per version
    thresholds = load_thresholds()
    if thresholds:
        verdict_table = pd.DataFrame(
            {
                "seuil attendu": {m: thresholds.global_[m].min for m in METRICS
                                  if m in thresholds.global_},
                "v1 (RAG seul)": {m: means.loc["v1 (RAG seul)", m] for m in METRICS},
                "v1 seuil atteint": {m: _verdict_label(thresholds, m, means.loc["v1 (RAG seul)", m])
                                     for m in METRICS},
                "v2 (RAG + SQL)": {m: means.loc["v2 (RAG + SQL)", m] for m in METRICS},
                "v2 seuil atteint": {m: _verdict_label(thresholds, m, means.loc["v2 (RAG + SQL)", m])
                                     for m in METRICS},
            }
        )
        verdict_table.index = [METRIC_LABELS[m] for m in verdict_table.index]
        verdict_table.to_csv(EVAL_DIR / "comparison_thresholds.csv")

    excluded = ", ".join(f"`{c}`" for c in EXCLUDED_FROM_GLOBAL)
    md = [
        "# Comparatif RAGAS v1 (RAG seul) vs v2 (RAG + Tool SQL)",
        "",
        "## Scores moyens globaux",
        "",
        f"> Moyennes calculées **hors {excluded}** : cette catégorie regroupe des "
        "refus légitimes que RAGAS note `answer_relevancy` = 0 par construction, "
        "ce qui pénaliserait la moyenne pour un comportement correct. Elle reste "
        "listée dans le détail par catégorie ci-dessous.",
        "",
        means.to_markdown(),
        "",
        "Delta v2 - v1 : " + ", ".join(f"{METRIC_LABELS[m]} {delta[m]:+.3f}" for m in METRICS),
        "",
    ]
    if thresholds:
        md += [
            "## Comparaison aux seuils de performance attendus",
            "",
            "Seuils definis et justifies dans `evaluation/thresholds.json`.",
            "",
            verdict_table.to_markdown(),
            "",
        ]
    md += [
        "## Scores moyens par catégorie",
        "",
        stacked.to_markdown(),
        "",
    ]
    (EVAL_DIR / "comparison.md").write_text("\n".join(md), encoding="utf-8")

    figures = EVAL_DIR / "figures"
    figures.mkdir(exist_ok=True)
    plot_global(means, figures / "global_comparison.png", thresholds)
    plot_by_category(by_cat, figures / "category_comparison.png", thresholds)

    print(means.to_markdown())
    print(f"\nOutputs written to {EVAL_DIR}/comparison*.{{csv,md}} and {figures}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
