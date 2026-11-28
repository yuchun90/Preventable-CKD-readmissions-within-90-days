"""
Bootstrap evaluation: merges LGR_bootstrapping.py and RF_KNN_XGBoost_bootstrapping.py.

The evaluate_100_splits() logic of the two original files was almost identical
(train_test_split -> race filter -> scale -> train -> metrics -> CI); they differed in:
  1. race filtering used two different interfaces (unified in data_utils.py)
  2. LGR reported only optimal-threshold metrics, while RF/KNN/XGBoost reported both
     default (0.5) and optimal-threshold metrics

Here a single function covers all models (selected via model_type) and keeps both
sets of threshold metrics.
"""

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, roc_curve, average_precision_score,
    fbeta_score, accuracy_score, precision_score, recall_score, f1_score,
)

from .config import FEATURE_COLS, TARGET_COL, N_SPLITS, TEST_SIZE
from .data_utils import filter_by_race, RaceSpec
from .metrics import calculate_additional_metrics, calculate_confidence_interval
from .models import get_model


def _compute_threshold_metrics(y_true, y_pred, suffix: str) -> dict:
    """Compute a full set of classification metrics from predicted labels at one threshold."""
    add_metrics = calculate_additional_metrics(y_true, y_pred)
    return {
        f"accuracy{suffix}": accuracy_score(y_true, y_pred),
        f"precision{suffix}": precision_score(y_true, y_pred, zero_division=0),
        f"recall{suffix}": recall_score(y_true, y_pred, zero_division=0),
        f"specificity{suffix}": add_metrics["specificity"],
        f"fpr{suffix}": add_metrics["fpr"],
        f"fnr{suffix}": add_metrics["fnr"],
        f"f1_score{suffix}": f1_score(y_true, y_pred, zero_division=0),
        f"f2_score{suffix}": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
    }, add_metrics


def evaluate_100_splits(
    model_type: str,
    race_columns: RaceSpec,
    race_name: str,
    df_all: pd.DataFrame,
    target_col: str = TARGET_COL,
    n_splits: int = N_SPLITS,
    test_size: float = TEST_SIZE,
    verbose: bool = True,
):
    """
    Run n_splits train/test splits for the given model. Returns the full metrics of each
    split (both default and optimal threshold) and a 95% CI summary per metric.

    target_col selects the outcome column to predict (default: TARGET_COL from config).
    To predict another target, pass a different target_col; there is no need to copy
    the evaluation logic.
    """
    results = []
    X = df_all[FEATURE_COLS]
    y = df_all[target_col]

    for i in range(n_splits):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=i, stratify=y
        )

        X_test_race, y_test_race = filter_by_race(X_test, y_test, race_columns)
        if len(X_test_race) == 0:
            if verbose:
                print(f"  Warning: No samples for {race_name} in split {i + 1}, skipping...")
            continue

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test_race)

        model = get_model(model_type, outcome=target_col)
        model.fit(X_train_scaled, y_train)

        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        y_pred_default = model.predict(X_test_scaled)

        auroc = roc_auc_score(y_test_race, y_prob)
        auprc = average_precision_score(y_test_race, y_prob)

        # Optimal threshold via Youden's index
        fpr_curve, tpr, thresholds = roc_curve(y_test_race, y_prob)
        youden_index = tpr - fpr_curve
        optimal_idx = np.argmax(youden_index)
        optimal_threshold = thresholds[optimal_idx]
        y_pred_optimal = (y_prob >= optimal_threshold).astype(int)

        default_metrics, _ = _compute_threshold_metrics(y_test_race, y_pred_default, "")
        optimal_metrics, add_optimal = _compute_threshold_metrics(y_test_race, y_pred_optimal, "_optimal")

        results.append({
            "split_id": i + 1,
            "random_state": i,
            "model": model_type,
            "race": race_name,
            "outcome": target_col,
            "auroc": auroc,
            "auprc": auprc,
            **default_metrics,
            **optimal_metrics,
            "optimal_threshold": optimal_threshold,
            "n_train": len(y_train),
            "n_test_total": len(y_test),
            "n_test_race": len(y_test_race),
            "prevalence_train": y_train.mean(),
            "prevalence_test_total": y_test.mean(),
            "prevalence_test_race": y_test_race.mean(),
            "tn": add_optimal["tn"],
            "fp": add_optimal["fp"],
            "fn": add_optimal["fn"],
            "tp": add_optimal["tp"],
        })

        if verbose and (i + 1) % 20 == 0:
            print(
                f"  [{model_type} / {race_name}] Completed {i + 1}/{n_splits} splits... "
                f"AUROC: {auroc:.4f}, AUPRC: {auprc:.4f}, "
                f"Spec(opt): {optimal_metrics['specificity_optimal']:.4f}"
            )

    results_df = pd.DataFrame(results)

    metric_cols = [c for c in results_df.columns if c not in (
        "split_id", "random_state", "model", "race", "outcome", "optimal_threshold",
        "n_train", "n_test_total", "n_test_race",
        "prevalence_train", "prevalence_test_total", "prevalence_test_race",
        "tn", "fp", "fn", "tp",
    )]
    ci_results = {m: calculate_confidence_interval(results_df[m].values) for m in metric_cols}

    return results_df, ci_results
