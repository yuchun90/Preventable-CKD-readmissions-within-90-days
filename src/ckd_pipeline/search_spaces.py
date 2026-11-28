"""
Search spaces and tuning settings (replaces the old tuning.py).

This module only defines WHAT to search and HOW MANY times. How models are built is
in models.py; how the search is run is in tune_grid_search.py / tune_bayesian.py.

Problems of the old tuning.py that are handled here:
  - Four copy-pasted Optuna objective functions -> one BAYES_SPACE spec + suggest_params()
  - BOUNDS was documentation only and drifted from the objectives -> removed;
    BAYES_SPACE is now the single source of truth
  - GRID_SEARCH_CV / BAYES_CV constants (the latter never used) -> a single CV_FOLDS,
    so both methods use the same CV and their results are comparable
"""

N_SEEDS = 10       # number of repeated random splits
CV_FOLDS = 3       # cross-validation folds used in tuning (Grid and Bayesian)
N_TRIALS = 30      # Bayesian trials per (seed, model)
SCORING = "roc_auc"

# Grid Search: discrete grids
GRID_SPACE = {
    "XGBoost": {
        "max_depth": [3, 5, 8],
        "learning_rate": [0.01, 0.1, 0.3],
        "n_estimators": [100, 300, 500],
        "subsample": [0.6, 0.8, 1.0],
    },
    "RF": {
        "n_estimators": [100, 300, 500],
        "max_depth": [3, 10, 20],
        "min_samples_split": [2, 10, 20],
    },
    "LogisticRegression": {
        "C": [0.001, 0.1, 1, 10, 100],
        "penalty": ["l1", "l2"],
    },
    "KNN": {
        "n_neighbors": [3, 10, 25, 50],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"],
    },
}

# Bayesian (Optuna): each parameter = (kind, low/choices, high, log-scale?)
#   ("int",   low, high, log)
#   ("float", low, high, log)
#   ("cat",   [choices], None, False)
BAYES_SPACE = {
    "XGBoost": {
        "max_depth": ("int", 3, 8, False),
        "learning_rate": ("float", 0.01, 0.3, True),
        "n_estimators": ("int", 100, 500, False),
        "subsample": ("float", 0.6, 1.0, False),
        "colsample_bytree": ("float", 0.6, 1.0, False),
    },
    "RF": {
        "n_estimators": ("int", 100, 500, False),
        "max_depth": ("int", 3, 20, False),
        "min_samples_split": ("int", 2, 20, False),
        "min_samples_leaf": ("int", 1, 10, False),
    },
    "LogisticRegression": {
        "C": ("float", 0.001, 100, True),
        "penalty": ("cat", ["l1", "l2"], None, False),
    },
    "KNN": {
        "n_neighbors": ("int", 3, 50, False),
        "weights": ("cat", ["uniform", "distance"], None, False),
        "metric": ("cat", ["euclidean", "manhattan"], None, False),
    },
}


def suggest_params(trial, model_type: str) -> dict:
    """Let an Optuna trial propose one set of hyperparameters according to BAYES_SPACE."""
    params = {}
    for name, (kind, a, b, log) in BAYES_SPACE[model_type].items():
        if kind == "int":
            params[name] = trial.suggest_int(name, a, b, log=log)
        elif kind == "float":
            params[name] = trial.suggest_float(name, a, b, log=log)
        elif kind == "cat":
            params[name] = trial.suggest_categorical(name, a)
        else:
            raise ValueError(f"Unknown space kind: {kind}")
    return params
