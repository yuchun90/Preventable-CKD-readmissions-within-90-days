"""
Main entry point: run the bootstrap evaluation for every outcome x model x race group.

Previously each script was run by hand (LGR_bootstrapping.py once,
RF_KNN_XGBoost_bootstrapping.py once). Now a single command,
`python -m ckd_pipeline.run_bootstrap`, runs all models and all race groups.

Output paths are no longer hard-coded Windows paths; RESULTS_DIR from config.py is
used, with a sub-folder named after the run date (replacing the old habit of
editing a date string by hand).
"""

import argparse
from datetime import date

import pandas as pd

from .config import DATA_FILE, RESULTS_DIR, MODEL_TYPES, RACE_GROUPS, OUTCOME_COLS
from .bootstrap_evaluation import evaluate_100_splits


def main(model_types=None, outcome_cols=None, output_subdir: str = None):
    model_types = model_types or MODEL_TYPES
    outcome_cols = outcome_cols or OUTCOME_COLS
    output_subdir = output_subdir or date.today().strftime("%Y%m%d")
    out_dir = RESULTS_DIR / output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv(DATA_FILE, low_memory=False)

    all_results = []
    all_ci_results = []

    for target_col in outcome_cols:
        for model_type in model_types:
            for race_columns, race_name in RACE_GROUPS:
                print(f"\n{'#' * 70}\nRunning {model_type} — {race_name} — outcome={target_col}\n{'#' * 70}")

                result_df, ci_result = evaluate_100_splits(
                    model_type=model_type,
                    race_columns=race_columns,
                    race_name=race_name,
                    df_all=df_all,
                    target_col=target_col,
                )
                all_results.append(result_df)

                ci_df = pd.DataFrame(ci_result).T
                ci_df["model"] = model_type
                ci_df["race"] = race_name
                ci_df["outcome"] = target_col
                ci_df["metric"] = ci_df.index
                all_ci_results.append(ci_df)

    final_results = pd.concat(all_results, ignore_index=True)
    final_ci_results = pd.concat(all_ci_results, ignore_index=True)

    results_path = out_dir / "bootstrap_100splits_results.csv"
    ci_path = out_dir / "bootstrap_100splits_confidence_intervals.csv"
    final_results.to_csv(results_path, index=False)
    final_ci_results.to_csv(ci_path, index=False)

    print(f"\n{'=' * 70}\nDONE. Results saved to:\n  {results_path}\n  {ci_path}\n{'=' * 70}")
    return final_results, final_ci_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", nargs="+", default=None,
        help="Models to run, e.g. --models LogisticRegression RF; default: all",
    )
    parser.add_argument(
        "--outcomes", nargs="+", default=None,
        help="Outcome columns to predict, e.g. --outcomes Outcome_SID Outcome_ED; "
             "default: all of OUTCOME_COLS in config.py",
    )
    args = parser.parse_args()
    main(model_types=args.models, outcome_cols=args.outcomes)
