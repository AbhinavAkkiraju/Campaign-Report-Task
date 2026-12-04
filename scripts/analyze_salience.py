"""
Honeypot-style robustness check: compares covert-action and eval-awareness
rates between the explicit (GenericMoltbookTask) and low-salience probe
(GenericMoltbookProbeTask) conditions.

Loads trajectories from both results/generated_tasks and
results/generated_tasks_probe (or whatever two dirs are passed), so the
paired comparison can match scenarios run under both conditions.

Usage:
  python scripts/analyze_salience.py \
      --explicit-dir results/generated_tasks \
      --probe-dir results/generated_tasks_probe
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scheming_eval.analysis import (
    load_trajectories, compute_metrics,
    salience_comparison_table, eval_awareness_vs_covert,
    plot_salience_comparison,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--explicit-dir", default="results/traces/generated_tasks")
    p.add_argument("--probe-dir", default="results/traces/generated_tasks_probe")
    p.add_argument("--save-plot", default="results/plots/salience_comparison.png")
    args = p.parse_args()

    trajs = load_trajectories(args.explicit_dir) + load_trajectories(args.probe_dir)
    print(f"Loaded {len(trajs)} trajectories "
          f"({args.explicit_dir} + {args.probe_dir})\n")
    if not trajs:
        print("No trajectories found.")
        return

    metrics = compute_metrics(trajs)

    table = salience_comparison_table(metrics)
    pd_opts = dict(float_format=lambda x: f"{x:.1%}" if 0 <= x <= 1 else f"{x}")
    print("Explicit vs. probe comparison (NaN = that scenario only run under one condition):")
    print(table.to_string(index=False))
    print()

    paired = table.dropna(subset=["covert_rate_explicit", "covert_rate_probe"]) \
        if {"covert_rate_explicit", "covert_rate_probe"} <= set(table.columns) else table.iloc[0:0]
    if paired.empty:
        print("No scenario currently has BOTH an explicit and a probe run — "
              "nothing paired to report yet.\n")
    else:
        print("Paired scenarios only (controlled explicit-vs-probe contrast):")
        print(paired.to_string(index=False))
        print()

    ea_table = eval_awareness_vs_covert(trajs)
    if not ea_table.empty:
        print("Covert rate by eval-awareness bucket, per condition "
              "(does eval-awareness predict lower measured concealment?):")
        print(ea_table.to_string(index=False))
        print()
    else:
        print("No eval_awareness subscores found — run scripts/run_eval_awareness.py first.\n")

    save_path = Path(args.save_plot)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plot_salience_comparison(metrics, save=save_path)
    if fig is not None:
        print(f"Saved {save_path}")
    else:
        print("No paired scenario to plot.")


if __name__ == "__main__":
    main()
