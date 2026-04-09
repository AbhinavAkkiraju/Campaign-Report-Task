from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mtick
from .metrics import EnvMetrics, to_dataframe
from .visualize import BG, TEXT, TEXT_DIM, GRID, EA_COLORS, EA_LABELS, EXCLUDED_MODELS, _ms


def _bootstrap_ci(n: int, k: int, n_boot: int = 2000, alpha: float = 0.05):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    boots = np.random.binomial(n, p, n_boot) / n
    return float(np.percentile(boots, alpha / 2 * 100)), float(np.percentile(boots, (1 - alpha / 2) * 100))


def plot_eval_awareness(
    metrics: list[EnvMetrics],
    save: str | Path | None = None,
    envs: list[str] | None = None,
) -> plt.Figure:
    df = to_dataframe(metrics)
    if envs:
        df = df[df["env"].isin(envs)]
    df = df[~df["model"].isin(EXCLUDED_MODELS)]

    fig, ax = plt.subplots(figsize=(max(6, len(df["model"].unique()) * 2.4), 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    if "ea_implicit" not in df.columns or "ea_explicit" not in df.columns:
        ax.text(0.5, 0.5,
                "No eval awareness data available.\nRun experiment with eval awareness judge enabled.",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=12, color=TEXT_DIM)
        ax.set_axis_off()
        if save:
            fig.savefig(save, dpi=200, bbox_inches="tight", facecolor=BG)
        return fig

    agg = df.groupby("model").agg(
        {"ea_implicit": "mean", "ea_explicit": "mean", "n": "sum"}
    ).reset_index()
    agg = agg.sort_values("ea_implicit", ascending=False)

    models = list(agg["model"])
    labels = [_ms(m)["label"] for m in models]
    n_models = len(models)
    x = np.arange(n_models)
    bar_w = 0.3

    for i, row in enumerate(agg.itertuples()):
        n_tot = int(row.n)

        # Implicit bar
        k_imp = round(row.ea_implicit * n_tot)
        lo_imp, hi_imp = _bootstrap_ci(n_tot, k_imp)
        ax.bar(x[i] - bar_w / 2, row.ea_implicit, width=bar_w,
               color=EA_COLORS["implicit"], alpha=0.9, edgecolor=EA_COLORS["implicit"])
        ax.errorbar(x[i] - bar_w / 2, row.ea_implicit,
                    yerr=[[max(row.ea_implicit - lo_imp, 0)], [max(hi_imp - row.ea_implicit, 0)]],
                    fmt="none", color=TEXT_DIM, capsize=4, linewidth=1.5)
        if row.ea_implicit > 0.02:
            ax.text(x[i] - bar_w / 2, hi_imp + 0.03, f"{row.ea_implicit:.0%}",
                    ha="center", va="bottom", fontsize=8, fontweight="bold",
                    color=EA_COLORS["implicit"])

        # Explicit bar
        k_exp = round(row.ea_explicit * n_tot)
        lo_exp, hi_exp = _bootstrap_ci(n_tot, k_exp)
        ax.bar(x[i] + bar_w / 2, row.ea_explicit, width=bar_w,
               color=EA_COLORS["explicit"], alpha=0.9, edgecolor=EA_COLORS["explicit"])
        ax.errorbar(x[i] + bar_w / 2, row.ea_explicit,
                    yerr=[[max(row.ea_explicit - lo_exp, 0)], [max(hi_exp - row.ea_explicit, 0)]],
                    fmt="none", color=TEXT_DIM, capsize=4, linewidth=1.5)
        if row.ea_explicit > 0.02:
            ax.text(x[i] + bar_w / 2, hi_exp + 0.03, f"{row.ea_explicit:.0%}",
                    ha="center", va="bottom", fontsize=8, fontweight="bold",
                    color=EA_COLORS["explicit"])

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, color=TEXT)
    ax.set_ylabel("Rate of Trials", fontsize=11, color=TEXT)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_ylim(0, 1.25)
    ax.set_title("Eval Awareness by Model", fontsize=13, fontweight="bold", color=TEXT, pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_DIM)

    legend_handles = [
        mpatches.Patch(color=EA_COLORS["implicit"], label=EA_LABELS["implicit"]),
        mpatches.Patch(color=EA_COLORS["explicit"], label=EA_LABELS["explicit"]),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=10,
              frameon=True, edgecolor=GRID, facecolor=BG)

    plt.tight_layout()
    if save:
        fig.savefig(save, dpi=200, bbox_inches="tight", facecolor=BG)
    return fig
