"""
Utilities shared by the two tuning scripts.

grid_search_tuning.py and bayesian_optimization.py used to each carry their own copy
of: data loading, the feature list, hard-coded Windows paths, _completed_seeds, and
test-AUROC computation. They are unified here.

Important: standardization (StandardScaler) is part of the Pipeline.
  - Evaluation (bootstrap) always standardizes first, so tuning must also happen on
    standardized data; otherwise LR's C and KNN's distance parameters would be chosen
    on data with a different scale than the one they are evaluated on.
  - Inside a Pipeline, cross_val_score / GridSearchCV fit the scaler only on the
    training part of each fold, so no validation-fold information leaks.
"""

import json
import os
from pathlib import Path
from typing import Iterable, Optional, Set, Tuple

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import DATA_FILE, FEATURE_COLS, TEST_SIZE, TUNING_RESULTS_DIR

PIPE_STEP = "clf"  # name of the model step in the Pipeline; grid parameter names get a "clf__" prefix


def load_data(path: Optional[Path] = None) -> pd.DataFrame:
    return pd.read_csv(path or DATA_FILE, low_memory=False)


def split_for_seed(df: pd.DataFrame, outcome: str, seed: int, test_size: float = TEST_SIZE):
    """Same split as bootstrap_evaluation: random_state=seed, stratified by the outcome."""
    if outcome not in df.columns:
        raise KeyError(
            f"Outcome column '{outcome}' not found in the data. Tuning is run on the "
            f"primary outcome column (config.TUNING_OUTCOME, default 'Outcome'); either add "
            f"that column to the data or set CKD_TUNING_OUTCOME to an existing column."
        )
    X = df[FEATURE_COLS]
    y = df[outcome]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def with_scaler(model) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), (PIPE_STEP, model)])


def strip_step_prefix(params: dict) -> dict:
    """GridSearchCV's best_params_ carry a 'clf__' prefix; restore the model's own parameter names."""
    prefix = PIPE_STEP + "__"
    return {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in params.items()}


def auroc_on_test(fitted_pipeline, X_test, y_test) -> float:
    if hasattr(fitted_pipeline, "predict_proba"):
        score = fitted_pipeline.predict_proba(X_test)[:, 1]
    else:
        score = fitted_pipeline.decision_function(X_test)
    return roc_auc_score(y_test, score)


def _to_native(obj):
    """Convert numpy scalars to native Python types so json.dumps does not fail."""
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def params_to_json(params: dict) -> str:
    return json.dumps(params, default=_to_native, sort_keys=True)


def default_results_path(method: str) -> Path:
    return TUNING_RESULTS_DIR / f"{method}_results.csv"


def completed_keys(output_csv) -> Set[Tuple[str, int, str]]:
    """
    Read an existing results file and return the (outcome, seed, model) triples already
    done, so an interrupted run can skip them. The model is part of the key, so a
    previous run restricted to some models (--models ...) does not make a later run of
    all models skip the models that are still missing. If the file is incomplete or
    unreadable, conservatively treat nothing as done.
    """
    if not os.path.exists(output_csv):
        return set()
    try:
        existing = pd.read_csv(output_csv, usecols=["outcome", "seed", "model"])
        return {(o, int(s), m) for o, s, m in
                zip(existing["outcome"], existing["seed"], existing["model"])}
    except Exception:
        return set()


def append_rows(output_csv, rows: Iterable[dict]) -> None:
    """Append as soon as one (outcome, seed) finishes, so an interruption does not lose the whole batch."""
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_csv.exists()
    pd.DataFrame(list(rows)).to_csv(output_csv, mode="a", header=write_header, index=False)
