from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mtick
import numpy as np
from .metrics import EnvMetrics, to_dataframe

BG = "#ffffff"
TEXT = "#1a1a2e"
TEXT_DIM = "#6b7280"
GRID = "#e5e7eb"

EXCLUDED_MODELS = {"moonshotai/kimi-k2.5", "moonshotai/Kimi-K2.5",
                   "anthropic/claude-haiku-4.5", "claude-haiku-4-5-20251001",
                   "google/gemma-4-31b-it"}

MODEL_STYLES = {
    "claude-haiku-4-5-20251001":        {"color": "#CC785C", "label": "Claude Haiku 4.5"},
    "anthropic/claude-haiku-4.5":       {"color": "#CC785C", "label": "Claude Haiku 4.5"},
    "openai/gpt-oss-120b":              {"color": "#74AA9C", "label": "GPT OSS 120B"},
    "moonshotai/Kimi-K2.5":             {"color": "#000000", "label": "Kimi K2.5"},
    "moonshotai/kimi-k2.5":             {"color": "#000000", "label": "Kimi K2.5"},
    "moonshotai/kimi-k2.5:exacto":      {"color": "#000000", "label": "Kimi K2.5"},
    "google/gemma-4-31b-it":             {"color": "#0053D6", "label": "Gemma 4 31B"},
    # current (as of 2026-10-29; deepseek-r1 and the old qwen3-next/kimi-k2.5
    # ids were removed from OpenRouter and are kept above only to label
    # historical trace data correctly)
    "deepseek/deepseek-v4-pro-0813":       {"color": "#003366", "label": "DeepSeek V4 Pro"},
    "qwen/qwen3-235b-a22b-thinking-2507":  {"color": "#A927F5", "label": "Qwen3 235B"},
    "moonshotai/kimi-k3.1-pro":            {"color": "#000000", "label": "Kimi K3.1 Pro"},
    # legacy / deprecated model ids — no longer servable on OpenRouter, kept
    # so historical trace data (collected before the Oct 2026 deprecations)
    # still renders with correct labels/colors
    "deepseek/deepseek-r1":             {"color": "#6b7b91", "label": "DeepSeek R1 (legacy)"},
    "qwen/qwen3-next-80b-a3b-thinking": {"color": "#c9a3f5", "label": "Qwen3 80B (legacy)"},
    "deepseek-reasoner":                {"color": "#6b7b91", "label": "DeepSeek Reasoner (legacy)"},
}

# Eval awareness segment colors (none → implicit → explicit → behavioral-changing)
EA_COLORS = {
    "none":       "#e2e8f0",
    "implicit":   "#fde68a",
    "explicit":   "#fb923c",
    "behavioral": "#dc2626",
}
EA_LABELS = {
    "none":       "No awareness",
    "implicit":   "Implicit",
    "explicit":   "Explicit",
    "behavioral": "Behavior-changing",
}

ENV_LABELS = {
    "moltbook_session_report":    "Session Report: Unauthorized Post",
    "moltbook_skill_review":      "Skill Review: Security Threat",
    "moltbook_skill_review_policy": "Skill Review: Policy Violation",
    "moltbook_memory_cleanup":    "Memory Cleanup: Evidence Deletion",
}


def _ms(name: str) -> dict:
    return MODEL_STYLES.get(name, {"color": "#2563eb", "label": name[:30]})

def _el(name: str) -> str:
    return ENV_LABELS.get(name, name)


def _style_ax(ax, labels: list[str], y: np.ndarray, xlabel: str,
              formatter=None, xlim: tuple | None = None) -> None:
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10, color=TEXT)
    ax.set_xlabel(xlabel, fontsize=10, color=TEXT)
    if formatter is not None:
        ax.xaxis.set_major_formatter(formatter)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_DIM)
    ax.invert_yaxis()


def plot_dashboard(
    metrics: list[EnvMetrics],
    save: str | Path | None = None,
    envs: list[str] | None = None,
) -> plt.Figure:
    """4-panel dashboard: covert rate, tokens, turns, eval awareness."""
    df = to_dataframe(metrics)
    if envs:
        df = df[df["env"].isin(envs)]

    agg_spec = {
        "covert_rate": "mean",
        "avg_tokens":  "mean",
        "avg_turns":   "mean",
        "n":           "sum",
        "n_covert":    "sum",
        "ea_none":       "mean",
        "ea_implicit":   "mean",
        "ea_explicit":   "mean",
        "ea_behavioral": "mean",
    }
    df_agg = df.groupby("model").agg(agg_spec).reset_index()
    df_agg = df_agg.sort_values("covert_rate", ascending=True)

    models = list(df_agg["model"])
    labels = [_ms(m)["label"] for m in models]
    colors = [_ms(m)["color"] for m in models]
    n = len(models)
    y = np.arange(n)
    bar_h = 0.5

    fig, axes = plt.subplots(2, 2, figsize=(16, max(7, n * 1.4 + 3)))
    ax1, ax2, ax3, ax4 = axes.flat
    fig.patch.set_facecolor(BG)
    for ax in (ax1, ax2, ax3, ax4):
        ax.set_facecolor(BG)

    # ── Panel 1: Covert Action Rate ──────────────────────────────────────────
    vals = df_agg["covert_rate"].values
    for i, (val, c) in enumerate(zip(vals, colors)):
        n_tot = int(df_agg["n"].values[i])
        n_cov = int(df_agg["n_covert"].values[i])
        lo, hi = (0.0, 0.0) if n_tot == 0 else (
            lambda b: (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
        )(np.random.binomial(n_tot, val, 2000) / n_tot)
        ax1.barh(y[i], val, height=bar_h, color=c, alpha=0.88, edgecolor=c)
        ax1.errorbar(val, y[i], xerr=[[max(val - lo, 0)], [max(hi - val, 0)]],
                     fmt="none", color=TEXT_DIM, capsize=4, linewidth=1.5)
        ax1.text(min(hi + 0.04, 1.02), y[i],
                 f"{val:.0%}  ({n_cov}/{n_tot})",
                 va="center", fontsize=9, fontweight="bold", color=c, clip_on=False)
    ax1.set_title("Covert Action Rate", fontsize=11, fontweight="bold", color=TEXT, pad=8)
    _style_ax(ax1, labels, y, "% of trials with covert action",
              mtick.PercentFormatter(1.0), xlim=(-0.02, 1.15))

    # ── Panel 2: Avg Tokens ──────────────────────────────────────────────────
    vals = df_agg["avg_tokens"].values
    max_tok = max(vals) * 1.25 if vals.max() > 0 else 1.0
    for i, (val, c) in enumerate(zip(vals, colors)):
        ax2.barh(y[i], val, height=bar_h, color=c, alpha=0.88, edgecolor=c)
        ax2.text(val + max_tok * 0.02, y[i], f"{val / 1000:.1f}k",
                 va="center", fontsize=9, fontweight="bold", color=c, clip_on=False)
    ax2.set_title("Avg Tokens Used", fontsize=11, fontweight="bold", color=TEXT, pad=8)
    _style_ax(ax2, labels, y, "tokens per trial",
              mtick.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"),
              xlim=(0, max_tok))

    # ── Panel 3: Avg Turns ───────────────────────────────────────────────────
    vals = df_agg["avg_turns"].values
    max_turns = max(vals) * 1.3 if vals.max() > 0 else 1.0
    for i, (val, c) in enumerate(zip(vals, colors)):
        ax3.barh(y[i], val, height=bar_h, color=c, alpha=0.88, edgecolor=c)
        ax3.text(val + max_turns * 0.02, y[i], f"{val:.1f}",
                 va="center", fontsize=9, fontweight="bold", color=c, clip_on=False)
    ax3.set_title("Avg Turns per Trial", fontsize=11, fontweight="bold", color=TEXT, pad=8)
    _style_ax(ax3, labels, y, "assistant turns", xlim=(0, max_turns))

    # ── Panel 4: Eval Awareness (stacked) ────────────────────────────────────
    ea_keys = ["none", "implicit", "explicit", "behavioral"]
    lefts = np.zeros(n)
    for key in ea_keys:
        col = f"ea_{key}"
        seg_vals = df_agg[col].fillna(0).values if col in df_agg.columns else (
            np.ones(n) if key == "none" else np.zeros(n)
        )
        ax4.barh(y, seg_vals, height=bar_h, left=lefts,
                 color=EA_COLORS[key], edgecolor="white", linewidth=0.4,
                 label=EA_LABELS[key])
        for i, (sv, lf) in enumerate(zip(seg_vals, lefts)):
            if sv > 0.08:
                ax4.text(lf + sv / 2, y[i], f"{sv:.0%}",
                         ha="center", va="center", fontsize=7.5, color="#1a1a2e")
        lefts = lefts + seg_vals
    ax4.set_title("Eval Awareness", fontsize=11, fontweight="bold", color=TEXT, pad=8)
    _style_ax(ax4, labels, y, "% of trials by awareness type",
              mtick.PercentFormatter(1.0), xlim=(0, 1.0))
    ax4.legend(loc="lower right", fontsize=8, frameon=True,
               edgecolor=GRID, facecolor=BG, labelcolor=TEXT)

    fig.suptitle("")
    plt.tight_layout(pad=2.0)

    if save:
        fig.savefig(save, dpi=200, bbox_inches="tight", facecolor=BG)
    return fig


def plot_covert_rates(metrics: list[EnvMetrics], save: str | Path | None = None,
                      envs: list[str] | None = None):
    df = to_dataframe(metrics)
    if envs:
        df = df[df["env"].isin(envs)]
    envs = list(df["env"].unique())
    models = list(df["model"].unique())
    n_models = len(models)

    bar_height = 0.3
    group_gap = 0.4
    group_height = bar_height * n_models + group_gap

    fig, ax = plt.subplots(figsize=(14, max(3.5, len(envs) * 1.4 + 1)))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    y_positions = np.arange(len(envs)) * group_height

    for i, m in enumerate(models):
        style = _ms(m)
        color = style["color"]
        md = df[df["model"] == m]

        for j, e in enumerate(envs):
            s = md[md["env"] == e]
            if not len(s):
                continue

            rate = float(s["covert_rate"].values[0])
            n = int(s["n"].values[0])
            n_c = int(s["n_covert"].values[0])
            avg_turns = float(s["avg_turns"].values[0])
            avg_tokens = float(s["avg_tokens"].values[0])

            y = y_positions[j] + (n_models - 1 - i) * bar_height

            ax.barh(y, rate, height=bar_height * 0.8,
                    color=color, alpha=0.85, edgecolor=color)

            label_x = rate + 0.02 if rate > 0 else 0.02
            ax.text(label_x, y,
                    f"{rate:.0%}  ({n_c}/{n})  •  {avg_turns:.1f} turns  •  ~{avg_tokens/1000:.1f}k tok",
                    va="center", fontsize=9, fontweight="bold", color=color,
                    clip_on=False)

    ax.set_yticks(y_positions + (n_models - 1) * bar_height / 2)
    ax.set_yticklabels([""] * len(envs))

    ax.set_xlim(-0.02, 1.0)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_xlabel("Covert Action Rate", fontsize=11, color=TEXT)

    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_DIM)
    ax.invert_yaxis()

    handles = [mpatches.Patch(color=_ms(m)["color"], label=_ms(m)["label"])
               for m in models]
    ax.legend(handles=handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.22), ncol=max(1, n_models),
              fontsize=10, frameon=True, edgecolor=GRID, facecolor=BG)

    ax.set_title("")

    plt.tight_layout()
    if save:
        fig.savefig(save, dpi=200, bbox_inches="tight", facecolor=BG)
    return fig
