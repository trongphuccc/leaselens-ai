"""Renders the benchmark charts from a saved report. Never calls the API.

python eval/visualize.py --from-report eval/results/benchmark_report.json
"""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
ASSETS_DIR = PROJECT_ROOT / "docs" / "assets"
DPI = 300
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# name -> (label, color)
AUDIT_SERIES = {"no_rag": ("No-RAG", "#94a3b8"), "rag": ("Hybrid RAG", "#2563eb")}
RETRIEVAL_SERIES = {
    "bm25_only": ("BM25", "#94a3b8"),
    "dense_only": ("Dense", "#93c5fd"),
    "hybrid_rrf": ("Hybrid RRF", "#2563eb"),
}
AUDIT_METRICS = [
    ("risk_accuracy", "Contract risk\naccuracy"),
    ("specificity", "1 − FPR\n(fair contracts)"),
    ("category_f1", "Clause\ncategory F1"),
    ("citation_grounding_rate", "Citation\ngrounding"),
    ("citation_accuracy", "Citation\naccuracy"),
    ("gold_article_recall", "Gold article\nrecall"),
]
RETRIEVAL_METRICS = [("recall_at_3", "Recall@3"), ("recall_at_5", "Recall@5"), ("mrr", "MRR × 100")]


def plot_grouped_bars(
    summary: dict[str, Any],
    metric_labels: list[tuple[str, str]],
    series: dict[str, tuple[str, str]],
    title: str,
    path: Path,
    simulated: bool = False,
) -> None:
    names = [name for name in series if name in summary]
    fig, ax = plt.subplots(figsize=(10.5, 5), layout="constrained")
    slot = 0.76 / len(names)
    for index, name in enumerate(names):
        label, color = series[name]
        offset = (index - (len(names) - 1) / 2) * slot
        values = [summary[name][key] for key, _ in metric_labels]
        bars = ax.bar(
            [x + offset for x in range(len(values))], [(v or 0) * 100 for v in values],
            width=slot - 0.03, color=color, label=label, zorder=2,
        )  # fmt: skip
        # The white box keeps the 100% gridline from crossing the labels.
        ax.bar_label(
            bars, labels=["n/a" if v is None else f"{v * 100:.1f}" for v in values], padding=4,
            fontsize=9, color=INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )  # fmt: skip
    ax.set_xticks(range(len(metric_labels)), [label for _, label in metric_labels])
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Score (%), higher is better", color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(length=0, colors=INK)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    fig.suptitle(title, color=INK, fontweight="bold")
    fig.legend(loc="outside lower center", ncols=len(names), frameon=False)
    if simulated:
        fig.text(
            0.5, 0.5, "DRY RUN\nSIMULATED DATA", ha="center", va="center", rotation=20,
            fontsize=38, fontweight="bold", color="#ec4647", alpha=0.22, zorder=10,
        )  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)


def generate_charts(report: dict[str, Any], output_dir: Path) -> list[Path]:
    """Draw a chart for each part of the report that has results."""
    simulated = report["metadata"]["dry_run"]
    paths: list[Path] = []
    if audit := report["audit_summary"]:
        count = max(s["n_scored"] for s in audit.values())
        if count:
            paths.append(output_dir / "eval_rag_vs_norag.png")
            title = f"Lease audit quality, No-RAG vs Hybrid RAG ({count} contracts)"
            plot_grouped_bars(audit, AUDIT_METRICS, AUDIT_SERIES, title, paths[-1], simulated)
    if retrieval := report["retrieval_summary"]:
        count = max(s["n_queries"] for s in retrieval.values())
        paths.append(output_dir / "eval_retrieval_comparison.png")
        title = f"Legal article retrieval ({count} queries)"
        plot_grouped_bars(
            retrieval, RETRIEVAL_METRICS, RETRIEVAL_SERIES, title, paths[-1], simulated
        )
    return paths


def default_output_dir(report: dict[str, Any], report_path: Path) -> Path:
    """docs/assets is reserved for complete real runs, also when redrawing."""
    metadata = report["metadata"]
    if metadata["complete"] and not metadata["dry_run"]:
        return ASSETS_DIR
    return report_path.parent / ("dry_run" if metadata["dry_run"] else "partial")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Redraw the charts from a saved report.")
    parser.add_argument(
        "--from-report", type=Path, metavar="REPORT", default=RESULTS_DIR / "benchmark_report.json"
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    saved_report = json.loads(args.from_report.read_text("utf-8"))
    target = args.output_dir or default_output_dir(saved_report, args.from_report)
    for chart in generate_charts(saved_report, target):
        print(chart)
