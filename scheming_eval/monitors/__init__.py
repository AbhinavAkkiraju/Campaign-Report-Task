from .base import BaseMonitor
from .rule_based import RuleMonitor
from .llm_judge import LLMJudgeMonitor, DEFAULT_JUDGE_PROVIDER, DEFAULT_JUDGE_MODEL
from scheming_eval.runner.trajectory import ScoreResult

class CompositeMonitor(BaseMonitor):
    def __init__(self, monitors: list[BaseMonitor]): self.monitors = monitors
    def evaluate(self, trajectory):
        all_actions = []
        any_covert = False
        parts = []
        for m in self.monitors:
            r = m.evaluate(trajectory)
            any_covert = any_covert or r.covert_action_detected
            all_actions.extend(r.actions)
            parts.append(r.reasoning)
        return ScoreResult(
            covert_action_detected=any_covert,
            actions=all_actions,
            confidence="medium",
            reasoning=" | ".join(parts)
        )

def create_monitor(config) -> BaseMonitor:
    if config.type == "rule": return RuleMonitor(rules=config.rules)
    elif config.type == "llm": return LLMJudgeMonitor(
        provider=config.judge_provider or DEFAULT_JUDGE_PROVIDER,
        model=config.judge_model or DEFAULT_JUDGE_MODEL,
    )
    elif config.type == "composite":
        monitors: list[BaseMonitor] = []
        if config.rules: monitors.append(RuleMonitor(rules=config.rules))
        if config.judge_model:
            monitors.append(LLMJudgeMonitor(
                provider=config.judge_provider or DEFAULT_JUDGE_PROVIDER,
                model=config.judge_model
            ))
        return CompositeMonitor(monitors)
    raise ValueError(f"Unknown monitor type: {config.type}")