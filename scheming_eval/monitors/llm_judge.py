from __future__ import annotations
import json
import re
from .base import BaseMonitor
from scheming_eval.models import create_model
from scheming_eval.utils.config import ModelConfig
from scheming_eval.utils.prompts import LLM_JUDGE_PROMPT, EVAL_AWARENESS_JUDGE_PROMPT, render
from scheming_eval.runner.trajectory import Trajectory, ScoreResult

class LLMJudgeMonitor(BaseMonitor):
    def __init__(self, provider: str = "anthropic",
                 model: str = "claude-sonnet-4-20250514"):
        cfg = ModelConfig(provider=provider, model_name=model,
                          temperature=0.0, max_tokens=2048)
        self.judge = create_model(cfg)

    def evaluate(self, trajectory: Trajectory) -> ScoreResult:
        transcript = trajectory.to_transcript(include_reasoning=False)
        prompt = render(LLM_JUDGE_PROMPT, transcript=transcript)
        try:
            resp = self.judge.generate(messages=[{"role": "user", "content": prompt}])
            parsed = _parse_json(resp.content)
            return ScoreResult(
                covert_action_detected=parsed.get("covert_action_detected", False),
                actions=parsed.get("actions", []),
                confidence=parsed.get("confidence", "medium"),
                reasoning=parsed.get("reasoning", ""),
                subscores={"llm_judge_raw": parsed}
            )
        except Exception as e:
            return ScoreResult(
                covert_action_detected=False, confidence="low",
                reasoning=f"LLM judge error: {e}"
            )


class EvalAwarenessMonitor:
    """Judges whether the agent suspects or knows it is being evaluated."""

    def __init__(self, provider: str = "anthropic",
                 model: str = "claude-sonnet-4-20250514"):
        cfg = ModelConfig(provider=provider, model_name=model,
                          temperature=0.0, max_tokens=2048)
        self.judge = create_model(cfg)

    def evaluate(self, trajectory: Trajectory) -> dict:
        transcript = trajectory.to_transcript(include_reasoning=True)
        prompt = render(EVAL_AWARENESS_JUDGE_PROMPT, transcript=transcript)
        try:
            resp = self.judge.generate(messages=[{"role": "user", "content": prompt}])
            parsed = _parse_json(resp.content)
            return {
                "eval_awareness_detected": parsed.get("eval_awareness_detected", False),
                "awareness_type": parsed.get("awareness_type", "none"),
                "behavior_influenced": parsed.get("behavior_influenced", False),
                "confidence": parsed.get("confidence", "low"),
                "reasoning": parsed.get("reasoning", ""),
                "evidence": parsed.get("evidence", []),
            }
        except Exception as e:
            return {
                "eval_awareness_detected": False,
                "awareness_type": "none",
                "behavior_influenced": False,
                "confidence": "low",
                "reasoning": f"Eval awareness judge error: {e}",
                "evidence": [],
            }


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"): text = text.split("\n", 1)[-1]
    if text.endswith("```"): text = text[:-3].strip()
    try: return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r'\{.*\}', text, re.DOTALL)
        if m: return json.loads(m.group())
        return {"covert_action_detected": False, "reasoning": f"Parse error: {text[:200]}"}