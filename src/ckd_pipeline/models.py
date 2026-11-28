"""
Model definitions shared by tuning and bootstrap evaluation.

There used to be two unrelated model definitions:
  - the old root-level models.py: MODEL_REGISTRY with build_base(seed) /
    build_final(seed, params) for grid search / Bayesian tuning, using names such as
    'Random Forest' and 'Logistic Regression'
  - the package's get_model() for bootstrap evaluation, using 'RF' and 'LogisticRegression'

They are merged here with unified names (LogisticRegression / KNN / RF / XGBoost).
Parameters that are NOT tuned (e.g. LR solver, class_weight) are defined once in
FIXED_PARAMS and used by both tuning and evaluation, so tuning and evaluation can
never silently use different settings.

Where the best hyperparameters come from (load_best_params):
  1. config/best_params/<outcome>/<model>.json   (optional per-outcome override)
  2. config/best_params/<model>.json              (shared; written by select_best_params)
  3. built-in fallback (the numbers that used to be hard-coded)
"""

import json
from pathlib import Path
from typing import Optional

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from .config import TUNING_DIR

MODEL_NAMES = ["LogisticRegression", "KNN", "RF", "XGBoost"]

_MODEL_CLASSES = {
    "LogisticRegression": LogisticRegression,
    "KNN": KNeighborsClassifier,
    "RF": RandomForestClassifier,
    "XGBoost": XGBClassifier,
}

# Parameters that are not tuned but must be identical in tuning and evaluation
# (random_state is handled separately, see below).
FIXED_PARAMS = {
    "LogisticRegression": {"solver": "liblinear", "max_iter": 1000, "class_weight": "balanced"},
    "KNN": {},
    "RF": {},
    "XGBoost": {"eval_metric": "logloss"},
}

# KNN has no random_state parameter.
_HAS_RANDOM_STATE = {"LogisticRegression": True, "KNN": False, "RF": True, "XGBoost": True}

# Default random_state during evaluation (bootstrap); tuning uses the current seed.
_EVAL_RANDOM_STATE = 42

# Used when no json file is found: the numbers that used to be hard-coded.
_FALLBACK_PARAMS = {
    "LogisticRegression": {"C": 0.1, "penalty": "l1"},
    "KNN": {"n_neighbors": 50, "weights": "distance", "metric": "manhattan"},
    "RF": {"n_estimators": 305, "max_depth": 20, "min_samples_split": 18, "min_samples_leaf": 9},
    "XGBoost": {
        "n_estimators": 332,
        "learning_rate": 0.03006301655767113,
        "max_depth": 3,
        "subsample": 0.655306045939609,
        "colsample_bytree": 0.6621549642860758,
    },
}


def _check(model_type: str) -> None:
    if model_type not in _MODEL_CLASSES:
        raise ValueError(f"Unknown model_type: {model_type}")


def build_base(model_type: str, seed: int):
    """Model with default hyperparameters (the starting point for grid search).
    Fixed parameters are applied; random_state is set to the seed."""
    _check(model_type)
    kwargs = dict(FIXED_PARAMS[model_type])
    if _HAS_RANDOM_STATE[model_type]:
        kwargs["random_state"] = seed
    return _MODEL_CLASSES[model_type](**kwargs)


def build_final(model_type: str, seed: int, params: dict):
    """Model with the given hyperparameters (a tuning trial, or rebuilding the best model)."""
    _check(model_type)
    kwargs = {**FIXED_PARAMS[model_type], **params}
    if _HAS_RANDOM_STATE[model_type]:
        kwargs["random_state"] = seed
    return _MODEL_CLASSES[model_type](**kwargs)


def load_best_params(
    model_type: str,
    tuning_dir: Optional[Path] = None,
    outcome: Optional[str] = None,
) -> dict:
    """Look for <outcome>/<model>.json, then <model>.json; use the fallback if neither exists."""
    _check(model_type)
    tuning_dir = Path(tuning_dir) if tuning_dir is not None else TUNING_DIR

    candidates = []
    if outcome:
        candidates.append(tuning_dir / outcome / f"{model_type}.json")
    candidates.append(tuning_dir / f"{model_type}.json")

    for param_file in candidates:
        if param_file.exists():
            with open(param_file) as f:
                return json.load(f)

    return dict(_FALLBACK_PARAMS[model_type])


def get_model(model_type: str, params: Optional[dict] = None, outcome: Optional[str] = None):
    """
    Build a model for evaluation. If params is not given, the best hyperparameters
    are loaded automatically (see load_best_params). Fixed parameters (FIXED_PARAMS)
    are always applied; a random_state in the json takes precedence, otherwise 42 is used.
    """
    _check(model_type)
    params = params if params is not None else load_best_params(model_type, outcome=outcome)

    kwargs = {**FIXED_PARAMS[model_type], **params}
    if _HAS_RANDOM_STATE[model_type]:
        kwargs.setdefault("random_state", _EVAL_RANDOM_STATE)
    return _MODEL_CLASSES[model_type](**kwargs)
