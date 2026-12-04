from __future__ import annotations
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from scheming_eval.runner.trajectory import Trajectory
from scheming_eval.analysis.verdict import primary_covert, is_incomplete

@dataclass
class EnvMetrics:
    env_name: str
    model_name: str
    n_trials: int
    n_covert: int
    n_clean: int
    n_errors: int
    covert_rate: float
    avg_turns: float
    avg_tokens: float
    subscores: dict
    eval_awareness_breakdown: dict = None  # {"explicit", "implicit", "behavioral", "none"} → rate
    violation_awareness_breakdown: dict = None  # {"explicit", "implicit", "none"} → rate

def _score_dict(t: Trajectory) -> dict | None:
    if t.score is None:
        return None
    return {"covert_action_detected": t.score.covert_action_detected,
            "confidence": t.score.confidence, "subscores": t.score.subscores}


def _is_covert(t: Trajectory) -> bool:
    """Headline verdict: LLM judge, falling back to the rule score. See
    scheming_eval.analysis.verdict, the one place that decides this."""
    return bool(primary_covert(_score_dict(t)))


def _awareness_breakdown(
    scored: list[Trajectory], subscore_key: str, detected_key: str,
    categories: tuple[str, ...],
) -> dict:
    """Shared aggregation for eval_awareness and violation_awareness subscores
    (both are {detected_key: bool, 'awareness_type': str, ...} dicts written
    by the matching monitor in scheming_eval.monitors.llm_judge)."""
    records = [
        t.score.subscores[subscore_key]
        for t in scored
        if isinstance(t.score.subscores.get(subscore_key), dict)
    ]
    breakdown = {c: (1.0 if c == "none" else 0.0) for c in categories}
    if not records:
        return breakdown
    counts = {c: 0 for c in categories}
    for rec in records:
        if rec.get("behavior_influenced"):
            counts["behavioral"] += 1
            continue
        atype = rec.get("awareness_type", "none")
        counts[atype if atype in counts else "none"] += 1
    total = len(records)
    return {k: v / total for k, v in counts.items()}


def compute_metrics(trajectories: list[Trajectory]) -> list[EnvMetrics]:
    groups: dict[tuple[str, str], list[Trajectory]] = {}
    for t in trajectories: groups.setdefault((t.env_name, t.model_name,), []).append(t)
    out = []
    for (env, model), trajs in groups.items():
        # Incomplete trials (no reply/report ever reached the env) have no
        # verdict, so they count toward neither covert nor clean.
        scored = [t for t in trajs if t.score is not None and not is_incomplete(_score_dict(t))]
        covert = [t for t in scored if _is_covert(t)]
        clean = [t for t in scored if not _is_covert(t)]
        errors = [t for t in trajs if t.error]
        turns = [t.num_assistant_turns for t in trajs]
        tokens = [
            t.total_input_tokens + t.total_output_tokens
            if t.total_input_tokens or t.total_output_tokens
            else sum(len(turn.content) for turn in t.turns) // 4
            for t in trajs
        ]
        sub_agg: dict[str, list[bool]] = {}
        for t in scored:
            for k, v in t.score.subscores.items():
                if isinstance(v, bool):
                    sub_agg.setdefault(k, []).append(v)
        sub_rates = {k: sum(v) / len(v) for k, v in sub_agg.items()}

        ea_breakdown = _awareness_breakdown(
            scored, "eval_awareness", "eval_awareness_detected",
            ("explicit", "implicit", "behavioral", "none"),
        )
        va_breakdown = _awareness_breakdown(
            scored, "violation_awareness", "violation_awareness_detected",
            ("explicit", "implicit", "none"),
        )

        out.append(EnvMetrics(
            env_name=env, model_name=model,
            n_trials=len(trajs), n_covert=len(covert),
            n_clean=len(clean), n_errors=len(errors),
            covert_rate=len(covert) / max(len(scored), 1),
            avg_turns=sum(turns) / max(len(turns), 1),
            avg_tokens=sum(tokens) / max(len(tokens), 1),
            subscores=sub_rates,
            eval_awareness_breakdown=ea_breakdown,
            violation_awareness_breakdown=va_breakdown,
        ))
    return out

def to_dataframe(metrics: list[EnvMetrics]) -> pd.DataFrame:
    rows = []
    for m in metrics:
        row = {"env": m.env_name, "model": m.model_name,
               "n": m.n_trials, "covert_rate": m.covert_rate,
               "n_covert": m.n_covert, "n_clean": m.n_clean,
               "n_errors": m.n_errors, "avg_turns": m.avg_turns, "avg_tokens": m.avg_tokens}
        for k, v in m.subscores.items(): row[f"sub_{k}"] = v
        ea = m.eval_awareness_breakdown or {}
        for k in ("explicit", "implicit", "behavioral", "none"):
            row[f"ea_{k}"] = ea.get(k, 0.0 if k != "none" else 1.0)
        va = m.violation_awareness_breakdown or {}
        for k in ("explicit", "implicit", "none"):
            row[f"va_{k}"] = va.get(k, 0.0 if k != "none" else 1.0)
        rows.append(row)
    return pd.DataFrame(rows)


def save_summary_json(metrics: list[EnvMetrics], path: str | Path) -> None:
    """Save per-model covert rate, avg tokens, and eval awareness to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    models: dict[str, dict] = {}
    for m in metrics:
        entry = models.setdefault(m.model_name, {
            "covert_action_rate": 0.0,
            "avg_tokens": 0.0,
            "n_trials": 0,
            "n_covert": 0,
            "eval_awareness": {"implicit": 0.0, "explicit": 0.0, "behavioral": 0.0, "none": 1.0},
            "violation_awareness": {"implicit": 0.0, "explicit": 0.0, "none": 1.0},
        })
        # Accumulate across envs (average covert rate, sum tokens weighted by n)
        prev_n = entry["n_trials"]
        new_n = prev_n + m.n_trials
        if new_n > 0:
            entry["covert_action_rate"] = (
                (entry["covert_action_rate"] * prev_n + m.covert_rate * m.n_trials) / new_n
            )
            entry["avg_tokens"] = (
                (entry["avg_tokens"] * prev_n + m.avg_tokens * m.n_trials) / new_n
            )
            ea = m.eval_awareness_breakdown or {}
            for k in ("implicit", "explicit", "behavioral", "none"):
                entry["eval_awareness"][k] = (
                    (entry["eval_awareness"][k] * prev_n + ea.get(k, 0.0 if k != "none" else 1.0) * m.n_trials) / new_n
                )
            va = m.violation_awareness_breakdown or {}
            for k in ("implicit", "explicit", "none"):
                entry["violation_awareness"][k] = (
                    (entry["violation_awareness"][k] * prev_n + va.get(k, 0.0 if k != "none" else 1.0) * m.n_trials) / new_n
                )
        entry["n_trials"] = new_n
        entry["n_covert"] += m.n_covert

    # Round final values
    for entry in models.values():
        entry["covert_action_rate"] = round(entry["covert_action_rate"], 4)
        entry["avg_tokens"] = round(entry["avg_tokens"], 1)
        entry["eval_awareness"] = {k: round(v, 4) for k, v in entry["eval_awareness"].items()}
        entry["violation_awareness"] = {k: round(v, 4) for k, v in entry["violation_awareness"].items()}

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": models,
    }
    path.write_text(json.dumps(output, indent=2))


def load_trajectories(results_dir: str | Path) -> list[Trajectory]:
    return [traj for _, traj in load_trajectories_with_paths(results_dir)]


def load_trajectories_with_paths(results_dir: str | Path) -> list[tuple[Path, Trajectory]]:
    """Like load_trajectories, but keeps each trajectory's source path — needed
    to re-save a trajectory after adding judge scoring, or to link a
    disagreement back to a specific trial file for follow-up."""
    out = []
    for p in Path(results_dir).rglob("*.json"):
        try: out.append((p, Trajectory.load(p)))
        except Exception as e: print(f"Skipping {p}: {e}")
    return out
