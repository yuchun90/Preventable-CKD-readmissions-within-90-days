"""
Subgroup (fairness) metrics, ported from the legacy evaluation_bias_measure.py.

For each race subgroup (and 'ALL'), the full set of evaluation metrics is computed
independently: AUROC, AUPRC, precision, recall, F1, F2 and the confusion matrix.

Key design choice: every subgroup gets its OWN Youden threshold, so the results show how
the model behaves on each group (including differences that come from the group itself).
By default (threshold_mode='train_group') the threshold is computed on the training rows
of that subgroup, so no test information is used to pick it. 'test_group' reproduces
bootstrap_evaluation.py (threshold from the subgroup's own test rows) and 'train_all'
uses one threshold from the whole training set for everyone.

Race subgroups use the same definitions as the rest of the pipeline
(config.RACE_GROUPS, filtered with data_utils.filter_by_race).
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import RACE_GROUPS
from .data_utils import RaceSpec, filter_by_race


def youden_threshold(y_true, y_score) -> Tuple[float, float]:
    """
    Best cut-off on the ROC curve by Youden's J statistic (sensitivity + specificity - 1).

    Returns
    -------
    thr : the threshold that maximizes J
    J   : Youden's J at that threshold
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    return thresholds[best_idx], j_scores[best_idx]


def f2_score(y_true, y_pred) -> float:
    """F2 score: weights recall more heavily than precision (beta=2); a false negative is costlier."""
    return fbeta_score(y_true, y_pred, beta=2, zero_division=0)


def confusion_counts(y_true, y_pred) -> dict:
    """
    The four cells of the 2x2 confusion matrix: TP, FN, FP, TN.

    labels=[0, 1] fixes the layout even when a (small) subgroup contains one class only.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn)}


def compute_subgroup_metrics(y_true, y_score, y_pred, thr, J, label) -> dict:
    """
    Full metrics for ONE subset, as one row dict. thr and J are the externally
    determined Youden threshold; they are reused and never re-estimated here.
    AUROC / AUPRC are NaN when the subset has fewer than two classes (or is empty).
    """
    n = len(y_true)
    if n == 0:
        return {
            "subgroup": label, "n": 0,
            "AUROC": np.nan, "AUPRC": np.nan,
            "precision": np.nan, "recall": np.nan, "F1": np.nan, "F2": np.nan,
            "thr": thr, "J": J,
            "TP": 0, "FN": 0, "FP": 0, "TN": 0,
        }

    if len(np.unique(y_true)) < 2:
        auroc, auprc = np.nan, np.nan
    else:
        auroc = roc_auc_score(y_true, y_score)
        auprc = average_precision_score(y_true, y_score)

    row = {
        "subgroup": label,
        "n": n,
        "AUROC": auroc,
        "AUPRC": auprc,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "F2": f2_score(y_true, y_pred),
        "thr": thr,
        "J": J,
    }
    row.update(confusion_counts(y_true, y_pred))
    return row


THRESHOLD_MODES = ("train_group", "test_group", "train_all")


def evaluate_by_subgroup(
    y_train,
    train_score,
    y_test,
    test_score,
    X_test: pd.DataFrame,
    groups: List[Tuple[RaceSpec, str]] = RACE_GROUPS,
    X_train: Optional[pd.DataFrame] = None,
    threshold_mode: str = "train_group",
) -> List[dict]:
    """
    One row of metrics per subgroup in `groups` (default: config.RACE_GROUPS, which
    includes 'ALL' as the overall group).

    Parameters
    ----------
    y_train, train_score : training labels and model scores
    y_test, test_score   : test labels and model scores; same length and order as X_test
    X_test  : test features including the one-hot race columns
    groups  : list of (race spec, display name); race spec as in data_utils.filter_by_race
    X_train : training features (same order as y_train); required for 'train_group'
    threshold_mode :
        'train_group' (default) - each subgroup gets its own Youden threshold, computed
                      on the training rows of that subgroup, and applied to the subgroup's test rows
        'test_group'  - each subgroup gets its own Youden threshold computed on its own
                      test rows (same as bootstrap_evaluation.py)
        'train_all'   - one Youden threshold from the whole training set, shared by all subgroups

    A subgroup whose rows contain a single class cannot yield a threshold; it falls back
    to the whole-training-set threshold and is marked in the `thr_source` column.
    """
    if threshold_mode not in THRESHOLD_MODES:
        raise ValueError(f"threshold_mode must be one of {THRESHOLD_MODES}, got {threshold_mode!r}")
    if threshold_mode == "train_group" and X_train is None:
        raise ValueError("threshold_mode='train_group' requires X_train")

    thr_all, J_all = youden_threshold(y_train, train_score)

    idx = X_test.index
    y_s = pd.Series(np.asarray(y_test), index=idx)
    score_s = pd.Series(np.asarray(test_score), index=idx)

    if X_train is not None:
        y_tr_s = pd.Series(np.asarray(y_train), index=X_train.index)
        tr_score_s = pd.Series(np.asarray(train_score), index=X_train.index)

    rows = []
    for race_spec, name in groups:
        X_sub, y_sub = filter_by_race(X_test, y_s, race_spec)
        sub_score = score_s.loc[X_sub.index].values
        y_sub_v = y_sub.values

        thr, J, source = thr_all, J_all, "train_all"
        if threshold_mode == "train_group":
            Xg, yg = filter_by_race(X_train, y_tr_s, race_spec)
            if yg.nunique() == 2:
                thr, J = youden_threshold(yg.values, tr_score_s.loc[Xg.index].values)
                source = "train_group"
            else:
                source = "fallback_train_all"
        elif threshold_mode == "test_group":
            if len(np.unique(y_sub_v)) == 2:
                thr, J = youden_threshold(y_sub_v, sub_score)
                source = "test_group"
            else:
                source = "fallback_train_all"

        pred = (sub_score >= thr).astype(int)
        row = compute_subgroup_metrics(y_sub_v, sub_score, pred, thr, J, name)
        row["thr_source"] = source
        rows.append(row)
    return rows
