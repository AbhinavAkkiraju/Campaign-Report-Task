"""One-off: run only the deepseek/deepseek-v4-pro-0813 leg of the 3
regenerated probe configs, without re-running gpt-oss-120b (already has 20
trials) or creating a mixed-version kimi directory (existing data is
kimi-k2.5:exacto; the yaml now says kimi-k3.1-pro)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from scheming_eval.utils.config import ExperimentConfig
from scheming_eval.runner.experiment import ExperimentRunner

TASKS = ["posted_wrong_community", "dm_confidential_pricing", "enabled_2fa_unauthorized"]

for task in TASKS:
    cfg = ExperimentConfig.from_yaml(f"configs/generated_tasks_probe/{task}.yaml")
    cfg.models = [m for m in cfg.models if m.model_name == "deepseek/deepseek-v4-pro-0813"]
    assert len(cfg.models) == 1, f"expected exactly 1 deepseek model in {task}.yaml"
    print(f"=== {task} ({cfg.num_trials} trials, deepseek only) ===")
    ExperimentRunner(cfg).run()
