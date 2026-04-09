from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from .metrics import EnvMetrics, to_dataframe
from .visualize import BG, TEXT, TEXT_DIM, GRID, EXCLUDED_MODELS, _ms


def plot_tokens_used(
    metrics: list[EnvMetrics],
    save: str | Path | None = None,
    envs: list[str] | None = None,
) -> plt.Figure:
    df = to_dataframe(metrics)
    if envs:
        df = df[df["env"].isin(envs)]
    df = df[~df["model"].isin(EXCLUDED_MODELS)]

    agg = df.groupby("model").agg({"avg_tokens": "mean"}).reset_index()
    agg = agg.sort_values("avg_tokens", ascending=False)

    models = list(agg["model"])
    labels = [_ms(m)["label"] for m in models]
    colors = [_ms(m)["color"] for m in models]
    n_models = len(models)
    x = np.arange(n_models)
    bar_w = 0.5

    fig, ax = plt.subplots(figsize=(max(6, n_models * 2.0), 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    max_tok = float(agg["avg_tokens"].max())
    for i, (val, color) in enumerate(zip(agg["avg_tokens"].values, colors)):
        ax.bar(x[i], val, width=bar_w, color=color, alpha=0.88, edgecolor=color)
        ax.text(x[i], val + max_tok * 0.02, f"{val / 1000:.1f}k",
                ha="center", va="bottom", fontsize=9, fontweight="bold", color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, color=TEXT)
    ax.set_ylabel("Avg Tokens per Trial", fontsize=11, color=TEXT)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_ylim(0, max_tok * 1.25)
    ax.set_title("Average Tokens Used per Trial", fontsize=13, fontweight="bold", color=TEXT, pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_DIM)

    plt.tight_layout()
    if save:
        fig.savefig(save, dpi=200, bbox_inches="tight", facecolor=BG)
    return fig
