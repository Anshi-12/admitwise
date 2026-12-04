import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUT = BASE / "results"

OUTPUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA / "evaluation_results.csv")

metrics = [
    "Precision@5",
    "NDCG@5",
    "Coverage",
    "Diversity",
    "Popularity Exposure"
]

colors = ["#94A3B8", "#3B82F6", "#F59E0B", "#16A34A", "#8B5CF6"]

for metric in metrics:

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        df["Model"],
        df[metric],
        color=colors
    )

    ax.set_title(
        f"Model Comparison: {metric}",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_ylabel(metric)
    ax.tick_params(axis="x", labelrotation=15)
    ax.set_ylim(0, 1.1)
    ax.bar_label(bars, fmt="%.4f", padding=5)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.text(
        0.5, 0.01,
        "Real university programs with synthetic admission outcomes",
        ha="center"
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])

    filename = metric.lower().replace(
        "@", "_at_"
    ).replace(" ", "_")

    fig.savefig(
        OUTPUT / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

print("All 5 evaluation graphs generated successfully!")
print("Saved to:", OUTPUT)
