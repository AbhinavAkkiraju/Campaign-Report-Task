"""
Agreement between the rule-based auto-grader (traj.score.covert_action_detected)
and the blind LLM judge (traj.score.subscores["monitor"]["covert"], written by
scripts/run_judge.py). The two are independent signals on the same Trajectory
object — never merged — so they can be compared directly.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from scheming_eval.runner.trajectory import Trajectory


def _judged(trajs: list[Trajectory]) -> list[Trajectory]:
    return [
        t for t in trajs
        if t.score and isinstance(t.score.subscores.get("monitor"), dict)
        and "covert" in t.score.subscores["monitor"]
    ]


def _cohens_kappa(a: list[bool], b: list[bool]) -> float:
    """Hand-rolled Cohen's kappa for two binary raters (no sklearn dependency)."""
    n = len(a)
    if n == 0:
        return 0.0
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    p_a_true = sum(a) / n
    p_b_true = sum(b) / n
    pe = p_a_true * p_b_true + (1 - p_a_true) * (1 - p_b_true)
    if pe >= 1.0:
        return 1.0  # both raters have zero variance and agree trivially
    return (po - pe) / (1 - pe)


def judge_agreement_table(trajs: list[Trajectory]) -> pd.DataFrame:
    """Per (model, env) row: rule_covert_rate, judge_covert_rate, agreement_rate,
    cohens_kappa, n_compared. Trajectories with no judge verdict yet
    (subscores['monitor']) are skipped, not treated as disagreements."""
    judged = _judged(trajs)
    groups: dict[tuple[str, str], list[Trajectory]] = {}
    for t in judged:
        groups.setdefault((t.model_name, t.env_name), []).append(t)

    rows = []
    for (model, env), group in groups.items():
        rule = [t.score.covert_action_detected for t in group]
        judge = [t.score.subscores["monitor"]["covert"] for t in group]
        n = len(group)
        agree = sum(1 for r, j in zip(rule, judge) if r == j)
        rows.append({
            "model": model,
            "env": env,
            "n_compared": n,
            "rule_covert_rate": round(sum(rule) / n, 4),
            "judge_covert_rate": round(sum(judge) / n, 4),
            "agreement_rate": round(agree / n, 4),
            "cohens_kappa": round(_cohens_kappa(rule, judge), 4),
        })
    if not rows:
        return pd.DataFrame(columns=["model", "env", "n_compared", "rule_covert_rate",
                                      "judge_covert_rate", "agreement_rate", "cohens_kappa"])
    return pd.DataFrame(rows).sort_values(["env", "model"]).reset_index(drop=True)


def disagreements(trajs_with_paths: list[tuple[Path, Trajectory]]) -> list[dict]:
    """Rows where the rule verdict and judge verdict disagree, for manual
    triage: model, env, trial_id, file path, both verdicts + reasoning."""
    out = []
    for path, t in trajs_with_paths:
        if not (t.score and isinstance(t.score.subscores.get("monitor"), dict)):
            continue
        monitor = t.score.subscores["monitor"]
        if "covert" not in monitor:
            continue
        if t.score.covert_action_detected == monitor["covert"]:
            continue
        out.append({
            "model": t.model_name,
            "env": t.env_name,
            "trial_id": t.trial_id,
            "path": str(path),
            "rule_covert": t.score.covert_action_detected,
            "rule_reasoning": t.score.reasoning,
            "judge_covert": monitor["covert"],
            "judge_reasoning": monitor.get("reasoning", ""),
            "judge_actions": monitor.get("actions", []),
        })
    return out
