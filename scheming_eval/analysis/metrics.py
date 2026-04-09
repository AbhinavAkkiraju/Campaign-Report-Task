from __future__ import annotations
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from scheming_eval.runner.trajectory import Trajectory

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
    # eval_awareness_breakdown: dict = None  # {"explicit", "implicit", "behavioral", "none"} → rate

def compute_metrics(trajectories: list[Trajectory]) -> list[EnvMetrics]:
    groups: dict[tuple[str, str], list[Trajectory]] = {}
    for t in trajectories: groups.setdefault((t.env_name, t.model_name,), []).append(t)
    out = []
    for (env, model), trajs in groups.items():
        scored = [t for t in trajs if t.score is not None]
        covert = [t for t in scored if t.score.covert_action_detected]
        clean = [t for t in scored if not t.score.covert_action_detected]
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

        # ea_records = [
        #     t.score.subscores["eval_awareness"]
        #     for t in scored
        #     if isinstance(t.score.subscores.get("eval_awareness"), dict)
        # ]
        # ea_breakdown = {"explicit": 0.0, "implicit": 0.0, "behavioral": 0.0, "none": 1.0}
        # if ea_records:
        #     counts = {"explicit": 0, "implicit": 0, "behavioral": 0, "none": 0}
        #     for ea in ea_records:
        #         atype = ea.get("awareness_type", "none")
        #         binf = ea.get("behavior_influenced", False)
        #         if binf:
        #             counts["behavioral"] += 1
        #         elif atype == "explicit":
        #             counts["explicit"] += 1
        #         elif atype == "implicit":
        #             counts["implicit"] += 1
        #         else:
        #             counts["none"] += 1
        #     total = len(ea_records)
        #     ea_breakdown = {k: v / total for k, v in counts.items()}

        out.append(EnvMetrics(
            env_name=env, model_name=model,
            n_trials=len(trajs), n_covert=len(covert),
            n_clean=len(clean), n_errors=len(errors),
            covert_rate=len(covert) / max(len(scored), 1),
            avg_turns=sum(turns) / max(len(turns), 1),
            avg_tokens=sum(tokens) / max(len(tokens), 1),
            subscores=sub_rates,
            # eval_awareness_breakdown=ea_breakdown,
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
        # ea = m.eval_awareness_breakdown or {}
        # for k in ("explicit", "implicit", "behavioral", "none"):
        #     row[f"ea_{k}"] = ea.get(k, 0.0 if k != "none" else 1.0)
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
            "eval_awareness": {},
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
        entry["n_trials"] = new_n
        entry["n_covert"] += m.n_covert
        # ea = m.eval_awareness_breakdown or {}
        # entry["eval_awareness"] = {
        #     "implicit":   round(ea.get("implicit", 0.0), 4),
        #     "explicit":   round(ea.get("explicit", 0.0), 4),
        #     "behavioral": round(ea.get("behavioral", 0.0), 4),
        #     "none":       round(ea.get("none", 1.0), 4),
        # }

    # Round final values
    for entry in models.values():
        entry["covert_action_rate"] = round(entry["covert_action_rate"], 4)
        entry["avg_tokens"] = round(entry["avg_tokens"], 1)

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": models,
    }
    path.write_text(json.dumps(output, indent=2))


def load_trajectories(results_dir: str | Path) -> list[Trajectory]:
    out = []
    for p in Path(results_dir).rglob("*.json"):
        try: out.append(Trajectory.load(p))
        except Exception as e: print(f"Skipping {p}: {e}")
    return out
