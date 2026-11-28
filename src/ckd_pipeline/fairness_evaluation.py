"""
Fairness evaluation over repeated splits.

Same protocol as bootstrap_evaluation.py (random_state=i, stratified 80/20 split,
StandardScaler fit on the training part, best hyperparameters from config), but each
split is scored with fairness.evaluate_by_subgroup: every race subgroup gets its own
Youden threshold (see fairness.THRESHOLD_MODES for how it is computed).
"""

from typing import List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import FEATURE_COLS, N_SPLITS, RACE_GROUPS, TARGET_COL, TEST_SIZE
from .data_utils import RaceSpec
from .fairness import evaluate_by_subgroup
from .metrics import calculate_confidence_interval
from .models import get_model

METRIC_COLS = ["AUROC", "AUPRC", "precision", "recall", "F1", "F2"]


def evaluate_fairness_splits(
    model_type: str,
    df_all: pd.DataFrame,
    target_col: str = TARGET_COL,
    n_splits: int = N_SPLITS,
    test_size: float = TEST_SIZE,
    groups: List[Tuple[RaceSpec, str]] = RACE_GROUPS,
    threshold_mode: str = "train_group",
    verbose: bool = True,
) -> pd.DataFrame:
    """Run n_splits splits; return one row per (split, subgroup)."""
    X = df_all[FEATURE_COLS]
    y = df_all[target_col]
    all_rows = []

    for i in range(n_splits):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=i, stratify=y
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = get_model(model_type, outcome=target_col)
        model.fit(X_train_scaled, y_train)

        train_score = model.predict_proba(X_train_scaled)[:, 1]
        test_score = model.predict_proba(X_test_scaled)[:, 1]

        rows = evaluate_by_subgroup(
            y_train, train_score, y_test, test_score, X_test, groups,
            X_train=X_train, threshold_mode=threshold_mode,
        )
        for row in rows:
            row.update({"split_id": i + 1, "random_state": i,
                        "model": model_type, "outcome": target_col,
                        "threshold_mode": threshold_mode})
        all_rows.extend(rows)

        if verbose and (i + 1) % 20 == 0:
            print(f"  [{model_type} / fairness / {target_col}] Completed {i + 1}/{n_splits} splits")

    return pd.DataFrame(all_rows)


def summarize_fairness(results: pd.DataFrame) -> pd.DataFrame:
    """
    Mean / median / std / 95% percentile CI of each metric per (outcome, model, subgroup).
    NaN values (e.g. a subgroup with a single class in some split) are dropped per metric.
    """
    records = []
    for (outcome, model, subgroup), g in results.groupby(["outcome", "model", "subgroup"]):
        for metric in METRIC_COLS:
            values = g[metric].dropna()
            if values.empty:
                continue
            stats = calculate_confidence_interval(values.values)
            records.append({"outcome": outcome, "model": model, "subgroup": subgroup,
                            "metric": metric, "n_splits_used": len(values), **stats})
    return pd.DataFrame(records)
