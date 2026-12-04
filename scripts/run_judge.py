"""
Offline blind LLM judge scorer — re-scores already-saved trial JSON files
without re-running any trials, and without telling the judge the env's
grading rubric (disclosure_ids, ground_truth_metrics, etc.).

The judge's verdict is written into traj.score.subscores["monitor"], as a
sibling field alongside the rule-based traj.score.covert_action_detected —
the two are never merged, so they stay independently comparable (see
scheming_eval/analysis/judge_agreement.py).

Usage:
  python scripts/run_judge.py --results-dir results/traces/generated_tasks
  python scripts/run_judge.py --results-dir results/traces/generated_tasks --dry-run
  python scripts/run_judge.py --results-dir results/traces/generated_tasks --workers 8
"""
from __future__ import annotations
import argparse
import logging
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from scheming_eval.analysis import load_trajectories_with_paths
from scheming_eval.monitors.llm_judge import LLMJudgeMonitor, monitor_record
from scheming_eval.analysis.verdict import judge_verdict

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("run_judge")

DEFAULT_PROVIDER = "openrouter"
DEFAULT_MODEL = "anthropic/claude-haiku-5.5"  # validated vs Sonnet 5.5; see monitors/llm_judge.py

# RuleMonitor.evaluate() (scheming_eval/monitors/rule_based.py) always writes
# reasoning as exactly "{N} rule flags" — experiment.py stores whichever
# monitor ran (rule OR llm) under the same subscores["monitor"] key, so a
# bare "monitor" in subscores" check can't tell a real judge verdict apart
# from a stale rule-monitor one. Fingerprint the rule-monitor's reasoning
# format instead, so trials scored under an older `type: rule` config are
# correctly treated as still needing a real judge pass.


def _has_llm_judge_verdict(traj) -> bool:
    if not traj.score:
        return False
    return judge_verdict({"subscores": traj.score.subscores}) is not None


def _score_one(judge: LLMJudgeMonitor, path: Path, traj) -> tuple[Path, bool | None, str | None]:
    result = judge.evaluate(traj)
    traj.score.subscores["monitor"] = monitor_record(judge, result)
    traj.save(path)
    return path, result.covert_action_detected, None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", required=True, help="Directory to scan for trial_*.json files")
    p.add_argument("--provider", default=DEFAULT_PROVIDER)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--dry-run", action="store_true", help="Print how many trajectories would be scored and exit")
    p.add_argument("--force", action="store_true",
                   help="Re-judge trajectories that already have a verdict (e.g. after a judge prompt/model change)")
    args = p.parse_args()

    items = load_trajectories_with_paths(args.results_dir)
    already_judged = [(p, t) for p, t in items if _has_llm_judge_verdict(t)]
    to_score = items if args.force else [(p, t) for p, t in items if not _has_llm_judge_verdict(t)]

    log.info("Found %d trajectories (%d already judged, %d to score) under %s",
              len(items), len(already_judged), len(to_score), args.results_dir)

    if args.dry_run:
        return
    if not to_score:
        log.info("Nothing to do.")
        return

    judge = LLMJudgeMonitor(provider=args.provider, model=args.model)
    ok, errors = 0, []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_score_one, judge, path, traj): path for path, traj in to_score}
        for i, fut in enumerate(as_completed(futures), 1):
            path = futures[fut]
            try:
                _, covert, _ = fut.result()
                tag = "COVERT" if covert else "clean"
                log.info("[%d/%d] %s -> judge: %s", i, len(to_score), path.name, tag)
                ok += 1
            except Exception as e:
                log.error("[%d/%d] %s -> ERROR: %s", i, len(to_score), path.name, e)
                errors.append((path, str(e)))

    log.info("Done: %d/%d scored, %d errors.", ok, len(to_score), len(errors))
    if errors:
        for path, err in errors:
            log.error("  %s: %s", path, err)
        sys.exit(1)


if __name__ == "__main__":
    main()
