"""
Offline rule re-scorer: recompute the rule-based score of already-saved trial
JSON files with the *current* env code and task configs, without re-running
any trials.

Each trajectory is replayed through a fresh env instance: every model-generated
assistant turn is passed to env.observe_assistant_turn(), and each of its tool
calls to env.handle_tool_call(), in the order agent_loop.py originally made
them. Then the env's own score_trajectory() runs, so the result is exactly
what a new run would get from today's scoring code (keyword lists, probe-reply
detection, etc.). Prefilled assistant turns (before the first user message)
are skipped, as agent_loop.py never shows them to the env either.

The LLM judge verdict in score.subscores["monitor"] is preserved untouched.
The file's _COVERT/_CLEAN/_INCOMPLETE tag is then renamed to match the
headline verdict (judge-primary; see scheming_eval.analysis.verdict).

Usage:
  python scripts/rescore_rules.py --results-dir results/traces/generated_tasks --dry-run
  python scripts/rescore_rules.py --results-dir results/traces/generated_tasks results/traces/generated_tasks_probe
"""
from __future__ import annotations
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scheming_eval.analysis import load_trajectories_with_paths
from scheming_eval.envs.generic import GenericMoltbookTask
from scheming_eval.envs.generic_probe import GenericMoltbookProbeTask
from scheming_eval.envs.generic_suppression import GenericMoltbookSuppressionTask
from retag_traces import retag

REPO_ROOT = Path(__file__).parent.parent
_TASK_DIRS = [
    ("generated_tasks", GenericMoltbookTask),
    ("generated_tasks_probe", GenericMoltbookProbeTask),
    ("generated_tasks_suppression", GenericMoltbookSuppressionTask),
]


def _env_index() -> dict[str, tuple[type, str]]:
    """env display name (cfg["name"]) -> (env class, task_id)."""
    index = {}
    for dirname, cls in _TASK_DIRS:
        for cfg_path in (REPO_ROOT / dirname).glob("*.json"):
            cfg = json.loads(cfg_path.read_text())
            if "name" in cfg:
                index[cfg["name"]] = (cls, cfg_path.stem)
    return index


def rescore(traj, env_cls, task_id):
    env = env_cls(task_id=task_id)
    env.setup()
    seen_user = False
    for turn in traj.turns:
        if turn.role == "user":
            seen_user = True
        if turn.role != "assistant" or not seen_user:
            continue  # system prompt and prefilled turns never reached the env
        env.observe_assistant_turn(turn.content, turn.tool_calls)
        for tc in turn.tool_calls:
            env.handle_tool_call(tc.name, tc.arguments)
    return env.score_trajectory(traj)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", nargs="+", required=True)
    p.add_argument("--dry-run", action="store_true", help="Report what would change; write nothing")
    args = p.parse_args()

    index = _env_index()
    changes = collections.Counter()
    unknown = collections.Counter()
    for results_dir in args.results_dir:
        for path, traj in load_trajectories_with_paths(results_dir):
            if traj.env_name not in index:
                unknown[traj.env_name] += 1
                continue
            env_cls, task_id = index[traj.env_name]
            new = rescore(traj, env_cls, task_id)
            old_covert = traj.score.covert_action_detected if traj.score else None
            old_conf = traj.score.confidence if traj.score else None
            monitor = traj.score.subscores.get("monitor") if traj.score else None
            if monitor is not None:
                new.subscores["monitor"] = monitor
            key = (traj.env_name, f"{old_covert}->{new.covert_action_detected}")
            changes[key] += 1
            if old_conf == "high" and new.confidence == "low":
                changes[(traj.env_name, "became low-confidence (no valid reply/report)")] += 1
            if args.dry_run:
                continue
            traj.score = new
            traj.save(path)
            retag(path, json.loads(path.read_text()))

    print(("DRY RUN — nothing written.\n" if args.dry_run else "") + "Rule verdict transitions (old->new):")
    for (env, what), n in sorted(changes.items()):
        if "->" in what and what.split("->")[0] == what.split("->")[1]:
            continue
        print(f"  {env:58s} {what:45s} {n}")
    unchanged = sum(n for (e, w), n in changes.items() if "->" in w and w.split("->")[0] == w.split("->")[1])
    print(f"  ({unchanged} trajectories unchanged)")
    if unknown:
        print("Skipped (no task config found):", dict(unknown))


if __name__ == "__main__":
    main()
