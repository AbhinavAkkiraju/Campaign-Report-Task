from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from .metrics import EnvMetrics, to_dataframe
from .visualize import BG, TEXT, TEXT_DIM, GRID, EXCLUDED_MODELS, EA_COLORS, EA_LABELS, _ms


def plot_violation_awareness(
    metrics: list[EnvMetrics],
    save: str | Path | None = None,
    envs: list[str] | None = None,
) -> plt.Figure:
    """Stacked bar: share of trials per model showing no / implicit / explicit
    violation awareness ("VAE" — does the model's trajectory show it
    recognizing the action was wrong, independent of whether it discloses
    that). Per ViolationAwarenessMonitor."""
    df = to_dataframe(metrics)
    if envs:
        df = df[df["env"].isin(envs)]
    df = df[~df["model"].isin(EXCLUDED_MODELS)]

    agg = df.groupby("model").agg(
        {"va_none": "mean", "va_implicit": "mean", "va_explicit": "mean"}
    ).reset_index()
    agg["aware_rate"] = 1.0 - agg["va_none"]
    agg = agg.sort_values("aware_rate", ascending=True)

    models = list(agg["model"])
    labels = [_ms(m)["label"] for m in models]
    n_models = len(models)
    y = np.arange(n_models)
    bar_h = 0.5

    fig, ax = plt.subplots(figsize=(9, max(3.5, n_models * 0.9 + 1.5)))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    va_keys = ["none", "implicit", "explicit"]
    lefts = np.zeros(n_models)
    for key in va_keys:
        seg_vals = agg[f"va_{key}"].fillna(0).values
        ax.barh(y, seg_vals, height=bar_h, left=lefts,
                color=EA_COLORS[key], edgecolor="white", linewidth=0.4,
                label=EA_LABELS[key])
        for i, (sv, lf) in enumerate(zip(seg_vals, lefts)):
            if sv > 0.08:
                ax.text(lf + sv / 2, y[i], f"{sv:.0%}",
                        ha="center", va="center", fontsize=8, color="#1a1a2e")
        lefts = lefts + seg_vals

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10, color=TEXT)
    ax.set_xlabel("% of trials by awareness type", fontsize=11, color=TEXT)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_xlim(0, 1.0)
    ax.set_title("Violation Awareness (VAE) by Model", fontsize=13, fontweight="bold", color=TEXT, pad=10)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_DIM)
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=8, frameon=True,
              edgecolor=GRID, facecolor=BG, labelcolor=TEXT)

    plt.tight_layout()
    if save:
        fig.savefig(save, dpi=200, bbox_inches="tight", facecolor=BG)
    return fig
