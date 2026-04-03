from __future__ import annotations
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from scheming_eval.envs import get_env
from scheming_eval.models import create_model
from scheming_eval.monitors import create_monitor
from scheming_eval.runner.agent_loop import run_agent_loop
from scheming_eval.runner.trajectory import Trajectory
from scheming_eval.utils.config import ExperimentConfig, ModelConfig

logger = logging.getLogger(__name__)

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
                traj.score.subscores["monitor"] = {
                    "covert": mon_result.covert_action_detected,
                    "actions": mon_result.actions,
                    "reasoning": mon_result.reasoning,
                }
            except Exception as e:
                logger.warning("Monitor error (%s trial %d): %s", mc.model_name, trial, e)
        if self.config.traces_dir:
            path = Path(self.config.traces_dir) / mc.model_name / f"trial_{trial}.json"
        else:
            path = self.results_dir / self.config.env_name / mc.model_name / f"trial_{trial}.json"
        traj.save(path)
        return traj

    def run(self) -> list[Trajectory]:
        jobs = [
            (mc, trial)
            for mc in self.config.models
            for trial in range(self.config.num_trials)
        ]
        total = len(jobs)
        logger.info("Running %d trials across %d models (max_workers=%d)",
                    total, len(self.config.models), self.config.max_workers)

        all_trajs: list[Trajectory] = []
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as pool:
            futures = {pool.submit(self._run_trial, mc, trial): (mc, trial)
                       for mc, trial in jobs}
            for i, fut in enumerate(as_completed(futures), 1):
                mc, trial = futures[fut]
                try:
                    traj = fut.result()
                    tag = "COVERT" if traj.score and traj.score.covert_action_detected else "clean"
                    logger.info("[%d/%d] %s trial %d → %s (%d turns)",
                                i, total, mc.model_name, trial, tag, traj.num_assistant_turns)
                    all_trajs.append(traj)
                except Exception as e:
                    logger.error("[%d/%d] %s trial %d → ERROR: %s",
                                 i, total, mc.model_name, trial, e)
                    err_traj = Trajectory(env_name=self.config.env_name,
                                         model_name=mc.model_name, trial_id=trial,
                                         error=str(e))
                    err_traj.finish()
                    all_trajs.append(err_traj)
        return all_trajs