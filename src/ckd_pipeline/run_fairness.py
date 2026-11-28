"""
Entry point: fairness evaluation for every outcome x model.

Usage:
    python -m ckd_pipeline.run_fairness [--models LogisticRegression RF] [--outcomes Outcome_SID]
                                        [--threshold-mode train_group|test_group|train_all]

Writes to results/<today's date>/:
    fairness_100splits_results.csv   one row per (outcome, model, split, subgroup)
    fairness_summary.csv             mean / median / std / 95% CI per subgroup and metric
"""

import argparse
from datetime import date

import pandas as pd

from .config import DATA_FILE, MODEL_TYPES, OUTCOME_COLS, RESULTS_DIR
from .fairness import THRESHOLD_MODES
from .fairness_evaluation import evaluate_fairness_splits, summarize_fairness


def main(model_types=None, outcome_cols=None, output_subdir: str = None,
         threshold_mode: str = "train_group"):
    model_types = model_types or MODEL_TYPES
    outcome_cols = outcome_cols or OUTCOME_COLS
    output_subdir = output_subdir or date.today().strftime("%Y%m%d")
    out_dir = RESULTS_DIR / output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv(DATA_FILE, low_memory=False)

    frames = []
    for target_col in outcome_cols:
        for model_type in model_types:
            print(f"\n{'#' * 70}\nFairness: {model_type} — outcome={target_col}\n{'#' * 70}")
            frames.append(evaluate_fairness_splits(
                model_type, df_all, target_col=target_col, threshold_mode=threshold_mode))

    results = pd.concat(frames, ignore_index=True)
    summary = summarize_fairness(results)

    results_path = out_dir / "fairness_100splits_results.csv"
    summary_path = out_dir / "fairness_summary.csv"
    results.to_csv(results_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(f"\n{'=' * 70}\nDONE. Results saved to:\n  {results_path}\n  {summary_path}\n{'=' * 70}")
    return results, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=None,
                        help="Models to run; default: all")
    parser.add_argument("--outcomes", nargs="+", default=None,
                        help="Outcome columns; default: all of OUTCOME_COLS in config.py")
    parser.add_argument("--threshold-mode", choices=THRESHOLD_MODES, default="train_group",
                        help="How each subgroup's Youden threshold is computed (default: train_group)")
    args = parser.parse_args()
    main(model_types=args.models, outcome_cols=args.outcomes, threshold_mode=args.threshold_mode)
