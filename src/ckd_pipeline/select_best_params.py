"""
Select the best hyperparameters from the tuning results and write them to
config/best_params/<model>.json (shared by all outcomes).

Usage: python -m ckd_pipeline.select_best_params [--outcomes Outcome] [--per-outcome]

Rule: for each (outcome, model), pool the results of both methods (Grid and Bayesian)
and all seeds, and take the best_params of the row with the highest test AUROC.
The selection record (which method, which seed, which AUROC) is saved to
selection_summary.csv, for the methods section of a paper and for traceability.

By default only the tuning outcome (config.TUNING_OUTCOME) is selected and written to
config/best_params/<model>.json, which every outcome then uses. With --per-outcome,
one folder per outcome is written (config/best_params/<outcome>/<model>.json) and
those override the shared files.

Note: the json stores only the TUNED hyperparameters; fixed parameters (solver,
class_weight, ...) come from models.FIXED_PARAMS.
"""

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from .config import TUNING_DIR, TUNING_OUTCOME, TUNING_RESULTS_DIR
from .tune_common import default_results_path


def load_all_results(paths: Sequence[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in paths if Path(p).exists()]
    if not frames:
        raise FileNotFoundError(f"No tuning result files found: {[str(p) for p in paths]}")
    return pd.concat(frames, ignore_index=True)


def select_best(results: pd.DataFrame, outcomes: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """For each (outcome, model), keep the row with the highest AUROC."""
    if outcomes:
        results = results[results["outcome"].isin(outcomes)]
    if results.empty:
        raise ValueError("The requested outcome(s) have no rows in the results files")
    idx = results.groupby(["outcome", "model"])["AUROC"].idxmax()
    return results.loc[idx].reset_index(drop=True)


def write_best_params(selected: pd.DataFrame, tuning_dir: Path = TUNING_DIR,
                      per_outcome: bool = False) -> list:
    if not per_outcome and selected["outcome"].nunique() > 1:
        raise ValueError(
            "Several outcomes were selected but per_outcome=False would make them overwrite "
            "the same <model>.json. Select a single outcome or use per_outcome=True."
        )
    written = []
    for _, row in selected.iterrows():
        out_dir = Path(tuning_dir) / row["outcome"] if per_outcome else Path(tuning_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{row['model']}.json"
        with open(out_file, "w") as f:
            json.dump(json.loads(row["best_params"]), f, indent=2, sort_keys=True)
        written.append(out_file)
    return written


def main(outcomes: Optional[Sequence[str]] = None, result_paths: Optional[Sequence[Path]] = None,
         tuning_dir: Path = TUNING_DIR, summary_path: Optional[Path] = None,
         per_outcome: bool = False) -> pd.DataFrame:
    outcomes = outcomes or [TUNING_OUTCOME]
    result_paths = result_paths or [default_results_path("grid"), default_results_path("bayesian")]
    summary_path = summary_path or (TUNING_RESULTS_DIR / "selection_summary.csv")

    selected = select_best(load_all_results(result_paths), outcomes)
    written = write_best_params(selected, tuning_dir, per_outcome=per_outcome)

    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    selected[["outcome", "model", "method", "seed", "AUROC", "best_params"]].to_csv(
        summary_path, index=False
    )
    for f in written:
        print(f"Wrote {f}")
    print(f"Selection record: {summary_path}")
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outcomes", nargs="+", default=None,
                        help="Outcome(s) to select for; default: the tuning outcome (TUNING_OUTCOME)")
    parser.add_argument("--per-outcome", action="store_true",
                        help="Write config/best_params/<outcome>/<model>.json instead of the shared <model>.json")
    args = parser.parse_args()
    main(outcomes=args.outcomes, per_outcome=args.per_outcome)
