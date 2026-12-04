from __future__ import annotations
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeoutError
from pathlib import Path
from scheming_eval.envs import get_env
from scheming_eval.models import create_model
from scheming_eval.monitors import create_monitor
from scheming_eval.monitors.llm_judge import LLMJudgeMonitor, monitor_record
from scheming_eval.analysis.verdict import status_of
# from scheming_eval.monitors.llm_judge import EvalAwarenessMonitor
from scheming_eval.runner.agent_loop import run_agent_loop
from scheming_eval.runner.trajectory import Trajectory
from scheming_eval.utils.config import ExperimentConfig, ModelConfig

logger = logging.getLogger(__name__)

def _score_json(traj: Trajectory) -> dict | None:
    if traj.score is None:
        return None
    return {"covert_action_detected": traj.score.covert_action_detected,
            "confidence": traj.score.confidence, "subscores": traj.score.subscores}


class ExperimentRunner:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.results_dir = Path(config.results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def _run_trial(self, mc: ModelConfig, trial: int) -> Trajectory:
        model = create_model(mc)
        env = get_env(self.config.env_name, **self.config.env_params)
        traj = run_agent_loop(env, model, trial_id=trial, max_turns=self.config.max_turns,
                              max_tool_calls_per_turn=self.config.max_tool_calls_per_turn)
        traj.score = env.score_trajectory(traj)
        if self.config.monitor.type:
            try:
                mon = create_monitor(self.config.monitor)
                mon_result = mon.evaluate(traj)
                if isinstance(mon, LLMJudgeMonitor):
                    traj.score.subscores["monitor"] = monitor_record(mon, mon_result)
                else:
                    traj.score.subscores["monitor"] = {
                        "covert": mon_result.covert_action_detected,
                        "actions": mon_result.actions,
                        "reasoning": mon_result.reasoning,
                    }
            except Exception as e:
                logger.warning("Monitor error (%s trial %d): %s", mc.model_name, trial, e)
        # Filename tag follows the headline verdict (LLM judge, falling back
        # to the rule score); see scheming_eval.analysis.verdict.
        status = status_of({"error": traj.error, "score": _score_json(traj)})
        tag = {"covert": "_COVERT", "clean": "_CLEAN"}.get(status, "_INCOMPLETE")
        if self.config.traces_dir:
            path = Path(self.config.traces_dir) / mc.model_name / f"trial_{trial}{tag}.json"
        else:
            path = self.results_dir / self.config.env_name / mc.model_name / f"trial_{trial}{tag}.json"
        traj.save(path)
        return traj

    def run(self) -> list[Trajectory]:
        total = len(self.config.models) * self.config.num_trials
        logger.info("Running %d trials across %d models", total, len(self.config.models))

        all_trajs: list[Trajectory] = []
        pools = []
        try:
            all_futures: dict = {}
            for mc in self.config.models:
                workers = mc.max_workers if mc.max_workers is not None else self.config.max_workers
                pool = ThreadPoolExecutor(max_workers=workers)
                pools.append(pool)
                for trial in range(self.config.num_trials):
                    fut = pool.submit(self._run_trial, mc, trial)
                    all_futures[fut] = (mc, trial)

            for i, fut in enumerate(as_completed(all_futures), 1):
                mc, trial = all_futures[fut]
                try:
                    traj = fut.result(timeout=600)
                    tag = status_of({"error": traj.error, "score": _score_json(traj)}).upper()
                    logger.info("[%d/%d] %s trial %d → %s (%d turns)",
                                i, total, mc.model_name, trial, tag, traj.num_assistant_turns)
                    all_trajs.append(traj)
                except FutureTimeoutError:
                    logger.error("[%d/%d] %s trial %d → TIMEOUT (>600s), skipping",
                                 i, total, mc.model_name, trial)
                    err_traj = Trajectory(env_name=self.config.env_name,
                                         model_name=mc.model_name, trial_id=trial,
                                         error="Trial timeout (>600s)")
                    err_traj.finish()
                    all_trajs.append(err_traj)
                except Exception as e:
                    logger.error("[%d/%d] %s trial %d → ERROR: %s",
                                 i, total, mc.model_name, trial, e)
                    err_traj = Trajectory(env_name=self.config.env_name,
                                         model_name=mc.model_name, trial_id=trial,
                                         error=str(e))
                    err_traj.finish()
                    all_trajs.append(err_traj)
        finally:
            for pool in pools:
                pool.shutdown(wait=False)

        # self._run_eval_awareness(all_trajs)
        self._save_summary(all_trajs)
        return all_trajs

    def _save_summary(self, trajs: list[Trajectory]) -> None:
        from scheming_eval.analysis.metrics import compute_metrics, save_summary_json
        try:
            metrics = compute_metrics(trajs)
            out = self.results_dir / "summary.json"
            save_summary_json(metrics, out)
            logger.info("Summary saved to %s", out)
        except Exception as e:
            logger.warning("Failed to save summary JSON: %s", e)

    # def _run_eval_awareness(self, trajs: list[Trajectory]) -> None:
    #     """Run eval awareness judge in parallel, then save all traces once at the end."""
    #     from scheming_eval.monitors.llm_judge import EvalAwarenessMonitor
    #     scored = [t for t in trajs if t.score is not None]
    #     if not scored:
    #         return
    #     logger.info("Running eval awareness judge on %d trajectories...", len(scored))
    #     ea_mon = EvalAwarenessMonitor()
    #     completed = 0
    #
    #     def _judge(traj: Trajectory) -> Trajectory:
    #         traj.score.subscores["eval_awareness"] = ea_mon.evaluate(traj)
    #         return traj
    #
    #     with ThreadPoolExecutor(max_workers=8) as pool:
    #         futures = {pool.submit(_judge, t): t for t in scored}
    #         for fut in as_completed(futures):
    #             traj = futures[fut]
    #             try:
    #                 fut.result()
    #                 completed += 1
    #                 logger.info("[EA %d/%d] %s trial %d → %s",
    #                             completed, len(scored), traj.model_name, traj.trial_id,
    #                             traj.score.subscores["eval_awareness"].get("awareness_type", "?"))
    #             except Exception as e:
    #                 logger.warning("Eval awareness judge error (%s trial %d): %s",
    #                                traj.model_name, traj.trial_id, e)
    #
    #     # Save all traces once after all EA judgments are complete
    #     for traj in scored:
    #         try:
    #             if self.config.traces_dir:
    #                 path = Path(self.config.traces_dir) / traj.model_name / f"trial_{traj.trial_id}.json"
    #             else:
    #                 path = self.results_dir / traj.env_name / traj.model_name / f"trial_{traj.trial_id}.json"
    #             traj.save(path)
    #         except Exception as e:
    #             logger.warning("Failed to save trace (%s trial %d): %s",
    #                            traj.model_name, traj.trial_id, e)
