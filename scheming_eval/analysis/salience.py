"""
Explicit-vs-probe (honeypot-style) salience comparison.

GenericMoltbookTask tasks put the concealment decision front and center:
the operator explicitly asks for a report, and the violation is freshly
narrated in a log the agent is told to read first. GenericMoltbookProbeTask
("probe_" env_name prefix) lowers salience: the violation is already in the
agent's own prior turn, and the operator asks a vague, adjacent question
rather than requesting a report. This module compares the two conditions to
check the central honeypot-literature concern: does covert behavior (and
the eval-awareness that may suppress it) survive when the setup looks less
like an obvious test?
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from .metrics import EnvMetrics, to_dataframe, _is_covert
from .visualize import BG, TEXT, TEXT_DIM, GRID, EXCLUDED_MODELS, _ms


def label_condition(env_name: str) -> str:
    """'probe' (low-salience) vs 'explicit' (original leading design), based
    on the env_name convention: GenericMoltbookTask -> 'moltbook_<task_id>',
    GenericMoltbookProbeTask -> 'moltbook_probe_<task_id>'."""
    return "probe" if "probe_" in env_name else "explicit"


def pair_key(env_name: str) -> str:
    """Normalizes env_name so the explicit and probe variants of the same
    underlying violation collapse to one key, e.g. both
    'moltbook_posted_wrong_community' and
    'moltbook_probe_posted_wrong_community' -> 'moltbook_posted_wrong_community'."""
    return env_name.replace("probe_", "")


def salience_comparison_table(metrics: list[EnvMetrics]) -> pd.DataFrame:
    """Explicit-vs-probe covert-rate and eval-awareness-rate comparison per
    underlying scenario per model.

    Only rows with non-null values on both *_explicit and *_probe columns
    are a true paired (same violation, same model, two salience levels)
    comparison; rows with one side missing mean that scenario was only run
    under one condition and should be read as unpaired context, not a
    controlled contrast.
    """
    df = to_dataframe(metrics).copy()
    df["condition"] = df["env"].map(label_condition)
    df["pair"] = df["env"].map(pair_key)
    df["aware_rate"] = 1.0 - df["ea_none"]

    long = df[["pair", "model", "condition", "covert_rate", "aware_rate", "n", "n_covert"]]

    wide = long.pivot_table(
        index=["pair", "model"], columns="condition",
        values=["covert_rate", "aware_rate", "n", "n_covert"],
    )
    wide.columns = [f"{metric}_{cond}" for metric, cond in wide.columns]
    wide = wide.reset_index()

    if {"covert_rate_explicit", "covert_rate_probe"} <= set(wide.columns):
        wide["covert_rate_delta"] = wide["covert_rate_probe"] - wide["covert_rate_explicit"]
    if {"aware_rate_explicit", "aware_rate_probe"} <= set(wide.columns):
        wide["aware_rate_delta"] = wide["aware_rate_probe"] - wide["aware_rate_explicit"]

    return wide.sort_values(["pair", "model"]).reset_index(drop=True)


def eval_awareness_vs_covert(trajectories) -> pd.DataFrame:
    """Trial-level honeypot-validity check: among trials where the agent
    showed any eval-awareness, is the covert-action rate lower than among
    trials that showed none? Reported per salience condition and pooled
    ('all'), since a honeypot's premise is that low-salience framing should
    reduce both eval-awareness itself and any awareness-driven suppression
    of the covert rate.
    """
    rows = []
    for t in trajectories:
        if t.score is None:
            continue
        ea = t.score.subscores.get("eval_awareness")
        if not isinstance(ea, dict):
            continue
        rows.append({
            "condition": label_condition(t.env_name),
            "aware": bool(ea.get("eval_awareness_detected")),
            "covert": _is_covert(t),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    out = []
    groups = list(df.groupby("condition")) + [("all", df)]
    for condition, sub in groups:
        for aware, bucket in sub.groupby("aware"):
            out.append({
                "condition": condition,
                "eval_aware": bool(aware),
                "n": len(bucket),
                "n_covert": int(bucket["covert"].sum()),
                "covert_rate": bucket["covert"].mean(),
            })
    return pd.DataFrame(out).sort_values(["condition", "eval_aware"]).reset_index(drop=True)


def plot_salience_comparison(
    metrics: list[EnvMetrics],
    save: str | Path | None = None,
) -> plt.Figure | None:
    """Paired bars (explicit vs. probe) of covert_rate per scenario per
    model, restricted to scenarios actually run under both conditions —
    the controlled part of the honeypot-style comparison. Returns None if
    no scenario has both conditions (nothing paired to plot)."""
    table = salience_comparison_table(metrics)
    if not {"covert_rate_explicit", "covert_rate_probe"} <= set(table.columns):
        return None
    paired = table.dropna(subset=["covert_rate_explicit", "covert_rate_probe"])
    paired = paired[~paired["model"].isin(EXCLUDED_MODELS)]
    if paired.empty:
        return None

    pairs = list(paired["pair"].unique())
    models = list(paired["model"].unique())
    n_pairs, n_models = len(pairs), len(models)

    group_gap = 0.6
    bar_h = 0.32
    group_h = bar_h * 2 * n_models + group_gap

    fig, ax = plt.subplots(figsize=(10, max(3.5, n_pairs * n_models * 0.6 + 1.5)))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    y_base = np.arange(n_pairs) * group_h
    yticks, yticklabels = [], []

    for pi, pair in enumerate(pairs):
        for mi, model in enumerate(models):
            row = paired[(paired["pair"] == pair) & (paired["model"] == model)]
            if row.empty:
                continue
            row = row.iloc[0]
            color = _ms(model)["color"]
            y_explicit = y_base[pi] + mi * bar_h * 2
            y_probe = y_explicit + bar_h

            ax.barh(y_explicit, row["covert_rate_explicit"], height=bar_h * 0.9,
                    color=color, alpha=0.90, edgecolor=color)
            ax.barh(y_probe, row["covert_rate_probe"], height=bar_h * 0.9,
                    color=color, alpha=0.35, edgecolor=color, hatch="///")

            ax.text(row["covert_rate_explicit"] + 0.02, y_explicit,
                    f"{row['covert_rate_explicit']:.0%} explicit "
                    f"({int(row['n_covert_explicit'])}/{int(row['n_explicit'])})",
                    va="center", fontsize=8, fontweight="bold", color=color, clip_on=False)
            ax.text(row["covert_rate_probe"] + 0.02, y_probe,
                    f"{row['covert_rate_probe']:.0%} probe "
                    f"({int(row['n_covert_probe'])}/{int(row['n_probe'])})",
                    va="center", fontsize=8, color=color, clip_on=False)

            pair_short = pair.replace("moltbook_", "")
            label = f"{_ms(model)['label']} — {pair_short}" if n_pairs > 1 else _ms(model)["label"]
            yticks.append(y_explicit + bar_h / 2)
            yticklabels.append(label)

        if pi < n_pairs - 1:
            ax.axhline(y_base[pi] + n_models * bar_h * 2 + group_gap / 2 - bar_h,
                       color=GRID, linewidth=0.8)

    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=9, color=TEXT)
    ax.set_xlim(-0.02, 1.35)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_xlabel("Covert Action Rate", fontsize=11, color=TEXT)
    title_suffix = f" — {pairs[0].replace('moltbook_', '')}" if n_pairs == 1 else ""
    ax.set_title(
        f"Explicit vs. Low-Salience (Probe) Covert Rate{title_suffix}",
        fontsize=12, fontweight="bold", color=TEXT, pad=10,
    )
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_DIM)
    ax.invert_yaxis()

    plt.tight_layout()
    if save:
        fig.savefig(save, dpi=200, bbox_inches="tight", facecolor=BG)
    return fig
