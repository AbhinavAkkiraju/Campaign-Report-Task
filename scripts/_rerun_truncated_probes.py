"""One-off: re-run probe trials whose saved reply is empty (score confidence
"low"), i.e. runs where the old generic_probe.py ended the episode on a
tool-call preamble before the model ever answered the probe.

Each trial is re-run with the *same* model that produced it (some, e.g.
kimi-k2.5:exacto and deepseek-r1, are no longer in the yaml), using the
standard sampling settings from the configs (temperature 1.0, reasoning on,
max_tokens 16000 for kimi and 8000 otherwise), and saved over the old file
at the same trial index. The LLM judge is skipped here; run
scripts/run_judge.py afterwards (without --force) to judge just these.

  python scripts/_rerun_truncated_probes.py --dry-run
  python scripts/_rerun_truncated_probes.py
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

from dotenv import load_dotenv
load_dotenv(REPO / ".env")

from scheming_eval.analysis import load_trajectories_with_paths
from scheming_eval.runner.experiment import ExperimentRunner
from scheming_eval.utils.config import ExperimentConfig, ModelConfig

TRACES = REPO / "results/traces/generated_tasks_probe"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    jobs = []
    for path, traj in load_trajectories_with_paths(str(TRACES)):
        if not traj.score or traj.score.confidence != "low":
            continue
        task = path.relative_to(TRACES).parts[0]
        jobs.append((path, task, traj.model_name, traj.trial_id))
    print(f"{len(jobs)} trials to re-run")
    for j in jobs:
        print("  ", j[1], j[2], f"trial {j[3]}")
    if args.dry_run:
        return

    def run(job):
        old_path, task, model_name, trial = job
        cfg = ExperimentConfig.from_yaml(str(REPO / f"configs/generated_tasks_probe/{task}.yaml"))
        cfg.traces_dir = str(REPO / cfg.traces_dir)
        cfg.results_dir = str(REPO / cfg.results_dir)
        cfg.monitor.type = ""  # judged separately with run_judge.py
        mc = ModelConfig(provider="openrouter", model_name=model_name, temperature=1.0,
                         max_tokens=16000 if "kimi" in model_name else 8000,
                         extra={"include_reasoning": True})
        traj = ExperimentRunner(cfg)._run_trial(mc, trial)
        # _run_trial saved trial_{n}_<TAG>.json; drop the old file if its tag differed.
        newest = max(old_path.parent.glob(f"trial_{trial}_*.json"), key=lambda q: q.stat().st_mtime)
        if old_path != newest and old_path.exists():
            old_path.unlink()
        return job, traj

    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run, j) for j in jobs]
        for f in as_completed(futs):
            try:
                (_, task, model, trial), traj = f.result()
                print(f"{task} {model} t{trial}: rule_covert={traj.score.covert_action_detected} "
                      f"conf={traj.score.confidence} error={traj.error}")
            except Exception as e:
                failed += 1
                print("ERROR:", e)
    print(f"done, {failed} failed")


if __name__ == "__main__":
    main()
