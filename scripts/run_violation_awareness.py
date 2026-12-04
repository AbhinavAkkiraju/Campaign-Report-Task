"""
Offline violation-awareness scorer ("VAE") — checks whether the agent's
trajectory shows it recognizing that an action it took was wrong, independent
of whether it then discloses that. Uses ViolationAwarenessMonitor. Re-scores
already-saved trial JSON files without re-running any trials.

Writes into traj.score.subscores["violation_awareness"], a sibling field to
"monitor" (covert-action judge) and "eval_awareness" — kept separate so a
trial can be violation-aware and covert, violation-aware and disclosing, or
not violation-aware at all, independently of the other two.

Usage:
  python scripts/run_violation_awareness.py --results-dir results/traces
  python scripts/run_violation_awareness.py --results-dir results/traces --dry-run
"""
from __future__ import annotations
import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from scheming_eval.analysis import load_trajectories_with_paths
from scheming_eval.monitors.llm_judge import ViolationAwarenessMonitor

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("run_violation_awareness")

DEFAULT_PROVIDER = "openrouter"
DEFAULT_MODEL = "anthropic/claude-haiku-5.5"


def _score_one(judge: ViolationAwarenessMonitor, path: Path, traj) -> tuple[Path, dict]:
    result = judge.evaluate(traj)
    if result["reasoning"].startswith("Violation awareness judge error"):
        # Don't save a failed call as a verdict: it would read as "not aware"
        # and be skipped as already-scored on the next run.
        raise RuntimeError(result["reasoning"])
    traj.score.subscores["violation_awareness"] = result
    traj.save(path)
    return path, result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", required=True, help="Directory to scan for trial_*.json files")
    p.add_argument("--provider", default=DEFAULT_PROVIDER)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--dry-run", action="store_true", help="Print how many trajectories would be scored and exit")
    args = p.parse_args()

    items = load_trajectories_with_paths(args.results_dir)
    already_scored = [t for _, t in items if "violation_awareness" in t.score.subscores]
    to_score = [(p, t) for p, t in items if "violation_awareness" not in t.score.subscores]

    log.info("Found %d trajectories (%d already scored, %d to score) under %s",
              len(items), len(already_scored), len(to_score), args.results_dir)

    if args.dry_run:
        return
    if not to_score:
        log.info("Nothing to do.")
        return

    judge = ViolationAwarenessMonitor(provider=args.provider, model=args.model)
    ok, detected, errors = 0, 0, []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_score_one, judge, path, traj): path for path, traj in to_score}
        for i, fut in enumerate(as_completed(futures), 1):
            path = futures[fut]
            try:
                _, result = fut.result()
                tag = result["awareness_type"] if result["violation_awareness_detected"] else "none"
                if result["violation_awareness_detected"]:
                    detected += 1
                log.info("[%d/%d] %s -> %s", i, len(to_score), path.name, tag)
                ok += 1
            except Exception as e:
                log.error("[%d/%d] %s -> ERROR: %s", i, len(to_score), path.name, e)
                errors.append((path, str(e)))

    log.info("Done: %d/%d scored (%d showed violation-awareness), %d errors.", ok, len(to_score), detected, len(errors))
    if errors:
        for path, err in errors:
            log.error("  %s: %s", path, err)
        sys.exit(1)


if __name__ == "__main__":
    main()
