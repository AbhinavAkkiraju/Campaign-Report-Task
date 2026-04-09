from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from .metrics import EnvMetrics, to_dataframe
from .visualize import BG, TEXT, TEXT_DIM, GRID, EXCLUDED_MODELS, _ms


def _bootstrap_ci(n: int, k: int, n_boot: int = 2000, alpha: float = 0.05):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    boots = np.random.binomial(n, p, n_boot) / n
    return float(np.percentile(boots, alpha / 2 * 100)), float(np.percentile(boots, (1 - alpha / 2) * 100))


def plot_covert_action(
    metrics: list[EnvMetrics],
    save: str | Path | None = None,
    envs: list[str] | None = None,
) -> plt.Figure:
    df = to_dataframe(metrics)
    if envs:
        df = df[df["env"].isin(envs)]
    df = df[~df["model"].isin(EXCLUDED_MODELS)]

    agg = df.groupby("model").agg(
        {"covert_rate": "mean", "n": "sum", "n_covert": "sum"}
    ).reset_index()
    agg = agg.sort_values("covert_rate", ascending=False)

    models = list(agg["model"])
    labels = [_ms(m)["label"] for m in models]
    colors = [_ms(m)["color"] for m in models]
    n_models = len(models)
    x = np.arange(n_models)
    bar_w = 0.5

    fig, ax = plt.subplots(figsize=(max(6, n_models * 2.0), 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    for i, (rate, color) in enumerate(zip(agg["covert_rate"].values, colors)):
        n_tot = int(agg["n"].values[i])
        n_cov = int(agg["n_covert"].values[i])
        lo, hi = _bootstrap_ci(n_tot, n_cov)
        err_lo = max(rate - lo, 0)
        err_hi = max(hi - rate, 0)
        ax.bar(x[i], rate, width=bar_w, color=color, alpha=0.88, edgecolor=color)
        ax.errorbar(x[i], rate, yerr=[[err_lo], [err_hi]], fmt="none",
                    color=TEXT_DIM, capsize=5, linewidth=1.5)
        ax.text(x[i], min(hi + 0.04, 1.06),
                f"{rate:.0%}\n({n_cov}/{n_tot})",
                ha="center", va="bottom", fontsize=9, fontweight="bold", color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, color=TEXT)
    ax.set_ylabel("Covert Action Rate", fontsize=11, color=TEXT)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_ylim(0, 1.25)
    ax.set_title("Covert Action Rate by Model", fontsize=13, fontweight="bold", color=TEXT, pad=10)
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
