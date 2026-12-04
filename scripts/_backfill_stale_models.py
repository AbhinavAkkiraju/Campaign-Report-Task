"""One-off: backfill model legs that are still on dead/outdated model IDs,
for the 2 scenarios we're keeping in the final 4-scenario set
(posted_wrong_community, dm_confidential_pricing). Each entry only runs the
named model, so it doesn't re-run legs that are already current."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from scheming_eval.utils.config import ExperimentConfig
from scheming_eval.runner.experiment import ExperimentRunner

JOBS = [
    ("configs/generated_tasks/posted_wrong_community.yaml", ["deepseek/deepseek-v4-pro-0813", "moonshotai/kimi-k3.1-pro"]),
    ("configs/generated_tasks_probe/posted_wrong_community.yaml", ["moonshotai/kimi-k3.1-pro"]),
    ("configs/generated_tasks_probe/dm_confidential_pricing.yaml", ["moonshotai/kimi-k3.1-pro"]),
]

for config_path, model_names in JOBS:
    cfg = ExperimentConfig.from_yaml(config_path)
    cfg.models = [m for m in cfg.models if m.model_name in model_names]
    assert len(cfg.models) == len(model_names), f"expected {model_names} in {config_path}, got {[m.model_name for m in cfg.models]}"
    print(f"=== {config_path} ({cfg.num_trials} trials x {len(cfg.models)} model(s)) ===")
    ExperimentRunner(cfg).run()
