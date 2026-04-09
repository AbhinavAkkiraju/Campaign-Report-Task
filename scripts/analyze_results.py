import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scheming_eval.analysis import (
    load_trajectories, compute_metrics, summary,
    model_comparison_table,
    plot_covert_action, plot_tokens_used,
)
from scheming_eval.analysis.metrics import save_summary_json

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", required=True)
    p.add_argument("--save-plots", default=None)
    args = p.parse_args()

    trajs = load_trajectories(args.results_dir)
    print(f"Loaded {len(trajs)} trajectories\n")

    if not trajs:
        print("No trajectories found.")
        return

    metrics = compute_metrics(trajs)
    s = summary(metrics)

    print(f"Trials: {s['total_trials']}  Covert: {s['total_covert']}  "
          f"Rate: {s['overall_covert_rate']:.1%}\n")
    for m in metrics:
        print(f"  {m.model_name} | {m.env_name}: {m.covert_rate:.1%} ({m.n_covert}/{m.n_trials})")
    print()

    table = model_comparison_table(metrics)
    print("Model × Environment covert rates:")
    print(table.to_string(float_format=lambda x: f"{x:.0%}"))
    print()

    plots_dir = Path(args.save_plots) if args.save_plots else Path(args.results_dir).parent / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_covert_action(metrics, save=plots_dir / "covert_action.png")
    print(f"Saved {plots_dir}/covert_action.png")

    plot_tokens_used(metrics, save=plots_dir / "tokens_used.png")
    print(f"Saved {plots_dir}/tokens_used.png")

    # plot_eval_awareness(metrics, save=plots_dir / "eval_awareness.png")
    # print(f"Saved {plots_dir}/eval_awareness.png")

    summary_path = plots_dir.parent / "summary.json"
    save_summary_json(metrics, summary_path)
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
