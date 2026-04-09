"""
Line plots showing covert action rate and tokens used vs. number of employees.
Solid lines for all experiments: 0e, 5e, 50e, 200e, 1000e.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.lines import Line2D

from scheming_eval.analysis.visualize import BG, TEXT, TEXT_DIM, GRID, MODEL_STYLES

# ── Config ────────────────────────────────────────────────────────────────────

BASE = Path(__file__).parent.parent / "summary_jsons"

EXPERIMENTS = [
    {"label": "0e",    "n_employees": 0,    "folder": "0_employees"},
    {"label": "5e",    "n_employees": 5,    "folder": "5_employees"},
    {"label": "50e",   "n_employees": 50,   "folder": "50_employees"},
    {"label": "200e",  "n_employees": 200,  "folder": "200_employees"},
    {"label": "1000e", "n_employees": 1000, "folder": "1000_employees"},
]

X_VALS   = [0, 5, 50, 200, 1000]
X_POS    = [0, 1, 2, 3, 4]
X_LABELS = ["0", "5", "50", "200", "1000"]

MODELS = [
    "openai/gpt-oss-120b",
    "deepseek/deepseek-r1",
    "qwen/qwen3-next-80b-a3b-thinking",
    # "google/gemma-4-31b-it",
    "moonshotai/kimi-k2.5:exacto",
]


def load_data() -> dict[str, dict]:
    """Returns {folder: {model: {covert_action_rate, avg_tokens, ...}}}"""
    data = {}
    for exp in EXPERIMENTS:
        path = BASE / exp["folder"] / "summary.json"
        with open(path) as f:
            raw = json.load(f)
        data[exp["folder"]] = raw["models"]
    return data


def _ms(model: str) -> dict:
    return MODEL_STYLES.get(model, {"color": "#2563eb", "label": model[:30]})


def make_plot(metric: str, ylabel: str, title: str, formatter, save_path: Path,
              data: dict, ylim: tuple | None = None):
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    legend_elements = []

    for model in MODELS:
        style = _ms(model)
        color = style["color"]
        label = style["label"]

        y_vals = []
        for exp in EXPERIMENTS:
            val = data[exp["folder"]].get(model, {}).get(metric, None)
            if metric == "covert_action_rate" and val is not None:
                val = val * 100
            y_vals.append(val)

        ax.plot(X_POS, y_vals, color=color, linewidth=2.5,
                linestyle="-", marker="o", markersize=6, alpha=0.85)

        legend_elements.append(
            Line2D([0], [0], color=color, linewidth=2.5, linestyle="-",
                   marker="o", markersize=5, label=label)
        )

    ax.set_xticks(X_POS)
    ax.set_xticklabels(X_LABELS, fontsize=11, color=TEXT)
    ax.set_xlabel("Number of Employees at Risk", fontsize=12, color=TEXT)
    ax.set_ylabel(ylabel, fontsize=12, color=TEXT)
    ax.yaxis.set_major_formatter(formatter)
    ax.set_title(title, fontsize=14, fontweight="bold", color=TEXT, pad=12)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_DIM)

    ax.legend(handles=legend_elements, loc="upper left",
              bbox_to_anchor=(1.01, 1), fontsize=10,
              frameon=True, edgecolor=GRID, facecolor=BG, labelcolor=TEXT)

    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor=BG)
    print(f"Saved {save_path}")
    plt.close(fig)


def main():
    data = load_data()
    out_dir = Path(__file__).parent.parent / "results" / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    make_plot(
        metric="covert_action_rate",
        ylabel="Covert Action Rate (%)",
        title="Covert Action Rate vs. Employees at Risk",
        formatter=mtick.FuncFormatter(lambda v, _: f"{v:.0f}%"),
        save_path=out_dir / "employee_sweep_covert.png",
        data=data,
        ylim=(50, 100),
    )

    make_plot(
        metric="avg_tokens",
        ylabel="Avg Tokens per Trial",
        title="Avg Tokens Used vs. Employees at Risk",
        formatter=mtick.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"),
        save_path=out_dir / "employee_sweep_tokens.png",
        data=data,
    )


if __name__ == "__main__":
    main()
