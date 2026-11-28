"""
Grid Search tuning.

Usage: python -m ckd_pipeline.tune_grid_search [--outcomes Outcome] [--models RF XGBoost]

By default tuning runs on the primary outcome column only (config.TUNING_OUTCOME,
i.e. `Outcome`); the best parameters are shared by all other outcomes.

For each (outcome, seed, model), one Grid Search is run (CV_FOLDS-fold CV on the
full training set). The best hyperparameters and the test AUROC of that seed are
recorded. select_best_params.py later picks the best combination across seeds and
methods and writes it to config/best_params. No subgroup (race) evaluation is done
here; that is the bootstrap's job.
"""

import argparse
import time
from typing import Optional, Sequence

import pandas as pd
from sklearn.model_selection import GridSearchCV

from .config import TUNING_OUTCOME
from .models import MODEL_NAMES, build_base
from .search_spaces import CV_FOLDS, GRID_SPACE, N_SEEDS, SCORING
from .tune_common import (
    PIPE_STEP, append_rows, completed_keys, default_results_path, load_data,
    params_to_json, split_for_seed, strip_step_prefix, auroc_on_test, with_scaler,
)

METHOD = "grid"


def run_grid_search(model_type, X_train, y_train, X_test, y_test, seed,
                    param_grid: Optional[dict] = None, n_jobs: int = 2) -> dict:
    """Grid Search for one (model, seed); returns one result row. param_grid can be overridden (for tests)."""
    param_grid = param_grid if param_grid is not None else GRID_SPACE[model_type]
    pipe = with_scaler(build_base(model_type, seed))
    prefixed_grid = {f"{PIPE_STEP}__{k}": v for k, v in param_grid.items()}

    t0 = time.time()
    search = GridSearchCV(pipe, prefixed_grid, cv=CV_FOLDS, scoring=SCORING, n_jobs=n_jobs)
    search.fit(X_train, y_train)
    tuning_time = time.time() - t0

    return {
        "method": METHOD,
        "seed": seed,
        "model": model_type,
        "tuning_time_sec": tuning_time,
        "best_params": params_to_json(strip_step_prefix(search.best_params_)),
        "best_score_cv": search.best_score_,
        "AUROC": auroc_on_test(search.best_estimator_, X_test, y_test),
    }


def main(outcomes: Optional[Sequence[str]] = None, models: Optional[Sequence[str]] = None,
         n_seeds: int = N_SEEDS, output_csv=None, df: Optional[pd.DataFrame] = None,
         param_grids: Optional[dict] = None, n_jobs: int = 2) -> pd.DataFrame:
    outcomes = outcomes or [TUNING_OUTCOME]
    models = models or MODEL_NAMES
    output_csv = output_csv or default_results_path(METHOD)
    df = df if df is not None else load_data()

    done = completed_keys(output_csv)
    for outcome in outcomes:
        for seed in range(n_seeds):
            todo = [m for m in models if (outcome, seed, m) not in done]
            if not todo:
                continue
            X_train, X_test, y_train, y_test = split_for_seed(df, outcome, seed)
            rows = []
            for model_type in todo:
                grid = (param_grids or {}).get(model_type)
                row = run_grid_search(model_type, X_train, y_train, X_test, y_test, seed,
                                      param_grid=grid, n_jobs=n_jobs)
                row["outcome"] = outcome
                rows.append(row)
            append_rows(output_csv, rows)
            print(f"[grid] outcome={outcome} seed={seed} done -> {output_csv}")

    return pd.read_csv(output_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outcomes", nargs="+", default=None,
                        help="Column(s) to tune on; default: the primary outcome (TUNING_OUTCOME)")
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args()
    print(main(outcomes=args.outcomes, models=args.models))
