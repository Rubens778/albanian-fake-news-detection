"""
Runs the full local modeling pipeline:
  1. Hyperparameter tuning  (Optuna, 100 trials per model)
  2. Train all classical models + ensembles  (skip-roberta)
  3. Evaluate on test set + all plots
  4. Interpretability (SHAP + LR tokens)
  5. Error analysis
  6. HTML report
"""
import subprocess
import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PYTHON = sys.executable
DATA   = "data/processed/dataset_processed.csv"
ROOT   = Path(__file__).parent


def run(cmd: list[str], step: str) -> None:
    logger.info("=" * 60)
    logger.info("STEP: %s", step)
    logger.info("=" * 60)
    result = subprocess.run(cmd, cwd=str(ROOT))
    if result.returncode != 0:
        logger.error("Step '%s' failed with exit code %d — aborting.", step, result.returncode)
        sys.exit(result.returncode)
    logger.info("Step '%s' complete.\n", step)


steps = [
    (
        [PYTHON, "-m", "modeling.tune", "--data", DATA, "--n-trials", "100"],
        "Hyperparameter tuning (100 trials × 4 models)",
    ),
    (
        [PYTHON, "-m", "modeling.train", "--data", DATA, "--skip-roberta"],
        "Train LR + LightGBM + XGBoost + CatBoost + ensembles",
    ),
    (
        [PYTHON, "-m", "modeling.evaluate"],
        "Evaluate all models on test set",
    ),
    (
        [PYTHON, "-m", "modeling.interpretability"],
        "SHAP feature importance + LR token analysis",
    ),
    (
        [PYTHON, "-m", "modeling.error_analysis", "--model", "stacking"],
        "Error analysis (stacking ensemble)",
    ),
    (
        [PYTHON, "-m", "modeling.evaluation_report"],
        "Generate HTML evaluation report",
    ),
]

if __name__ == "__main__":
    for cmd, name in steps:
        run(cmd, name)
    logger.info("ALL STEPS COMPLETE.")
    logger.info("Reports → %s", ROOT / "reports")
    logger.info("HTML   → %s", ROOT / "reports" / "evaluation_report.html")
