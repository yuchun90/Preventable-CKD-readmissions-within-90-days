"""
Bayesian Optimization (Optuna) tuning.

Usage: python -m ckd_pipeline.tune_bayesian [--outcomes Outcome] [--models RF XGBoost]

By default tuning runs on the primary outcome column only (config.TUNING_OUTCOME,
i.e. `Outcome`); the best parameters are shared by all other outcomes.

Uses the same protocol as Grid Search so that the results can be compared directly:
  - standardization is part of the Pipeline (fit separately inside each fold)
  - CV_FOLDS-fold cross-validation on the full training set, scored by roc_auc
Difference from the old version: Bayesian used to run CV on only 80% of the training
set (X_tr) and passed an unused X_val into the objective; that extra split is removed.
"""

import argparse
import time
from typing import Optional, Sequence

import optuna
import pandas as pd
from sklearn.model_selection import cross_val_score

from .config import TUNING_OUTCOME
from .models import MODEL_NAMES, build_final
from .search_spaces import CV_FOLDS, N_SEEDS, N_TRIALS, SCORING, suggest_params
from .tune_common import (
    append_rows, completed_keys, default_results_path, load_data,
    params_to_json, split_for_seed, auroc_on_test, with_scaler,
)

METHOD = "bayesian"


def run_bayesian_opt(model_type, X_train, y_train, X_test, y_test, seed,
                     n_trials: int = N_TRIALS) -> dict:
    """Bayesian Optimization for one (model, seed); returns one result row."""

    def objective(trial):
        params = suggest_params(trial, model_type)
        pipe = with_scaler(build_final(model_type, seed, params))
        return cross_val_score(pipe, X_train, y_train, cv=CV_FOLDS, scoring=SCORING).mean()

    t0 = time.time()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    tuning_time = time.time() - t0

    best_pipe = with_scaler(build_final(model_type, seed, study.best_params))
    best_pipe.fit(X_train, y_train)

    return {
        "method": METHOD,
        "seed": seed,
        "model": model_type,
        "tuning_time_sec": tuning_time,
        "best_params": params_to_json(study.best_params),
        "best_score_cv": study.best_value,
        "AUROC": auroc_on_test(best_pipe, X_test, y_test),
    }


def main(outcomes: Optional[Sequence[str]] = None, models: Optional[Sequence[str]] = None,
         n_seeds: int = N_SEEDS, n_trials: int = N_TRIALS, output_csv=None,
         df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    outcomes = outcomes or [TUNING_OUTCOME]
    models = models or MODEL_NAMES
    output_csv = output_csv or default_results_path(METHOD)
    df = df if df is not None else load_data()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    done = completed_keys(output_csv)
    for outcome in outcomes:
        for seed in range(n_seeds):
            todo = [m for m in models if (outcome, seed, m) not in done]
            if not todo:
                continue
            X_train, X_test, y_train, y_test = split_for_seed(df, outcome, seed)
            rows = []
            for model_type in todo:
                row = run_bayesian_opt(model_type, X_train, y_train, X_test, y_test, seed,
                                       n_trials=n_trials)
                row["outcome"] = outcome
                rows.append(row)
            append_rows(output_csv, rows)
            print(f"[bayesian] outcome={outcome} seed={seed} done -> {output_csv}")

    return pd.read_csv(output_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outcomes", nargs="+", default=None,
                        help="Column(s) to tune on; default: the primary outcome (TUNING_OUTCOME)")
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args()
    print(main(outcomes=args.outcomes, models=args.models))
