"""
evaluation.py

Central place for all model-evaluation logic:
  1. Evaluation metrics: AUROC, AUPRC, precision, recall, F1, F2
     -> point estimates all use a cut-off chosen by the Youden threshold
     -> the threshold is determined on the WHOLE training set and applied to the
        test scores of every subgroup (i.e. one decision rule for everyone, the
        usual approach in bias analyses)
  2. Subgroup analysis: for Overall and for each requested race, compute the full
     set of 6 evaluation metrics + confusion matrix independently and return one
     row per subgroup, ready to be merged into a final results DataFrame.

Usage:
    from evaluation import evaluate_by_subgroup, youden_threshold, f2_score

Example of a race subgroup analysis (one-hot encoding, RACE_1 is the dropped reference):
    rows = evaluate_by_subgroup(
        y_train, train_score, y_test, test_score,
        X_test=X_test,
        races=['RACE_1', 'RACE_2'],
        race_labels={'RACE_1': 'White', 'RACE_2': 'Black'},
    )
    # rows is a list of length 1 (Overall) + len(races)
    # each element is a dict with the full metrics of that subgroup:
    #   {'subgroup': 'Overall', 'AUROC': ..., 'AUPRC': ..., 'precision': ..., ...}
    #   {'subgroup': 'White',   'AUROC': ..., 'AUPRC': ..., 'precision': ..., ...}
    #   {'subgroup': 'Black',   'AUROC': ..., 'AUPRC': ..., 'precision': ..., ...}
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_curve,
    confusion_matrix,
)


# ---------------------------------------------------------------------------
# 1. Youden threshold
# ---------------------------------------------------------------------------

def youden_threshold(y_true, y_score):
    """
    Find the best cut-off on the ROC curve with Youden's J statistic
    (= sensitivity + specificity - 1). This threshold is shared by all later
    point-estimate metrics (precision / recall / F1 / F2 / confusion matrix).

    Parameters
    ----------
    y_true : array-like, true labels (0/1)
    y_score : array-like, predicted probabilities or decision-function scores

    Returns
    -------
    thr : float, the best threshold
    J : float, Youden's J at that threshold
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    thr = thresholds[best_idx]
    J = j_scores[best_idx]
    return thr, J


# ---------------------------------------------------------------------------
# 2. F2 score
# ---------------------------------------------------------------------------

def f2_score(y_true, y_pred):
    """
    F2 score: weights recall more heavily than F1 (beta=2).
    Common in clinical / screening settings, where missing a positive
    (false negative) is usually more costly.
    """
    return fbeta_score(y_true, y_pred, beta=2, zero_division=0)


# ---------------------------------------------------------------------------
# 3. Confusion matrix (TP, FN, FP, TN)
# ---------------------------------------------------------------------------

def confusion_counts(y_true, y_pred):
    """
    Return the four cells of the standard 2x2 confusion matrix: TP, FN, FP, TN.

    labels=[0, 1] fixes the order explicitly, so the shape does not change when a
    subgroup is so small that it contains only one class.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn)}


# ---------------------------------------------------------------------------
# 4. Race one-hot columns
# ---------------------------------------------------------------------------

DEFAULT_RACE_COLUMNS = ['RACE_2', 'RACE_3', 'RACE_4', 'RACE_5', 'RACE_6']
ALL_RACE_CATEGORIES = ['RACE_1'] + DEFAULT_RACE_COLUMNS


def race_subgroup_mask(X, race, all_race_columns=DEFAULT_RACE_COLUMNS):
    """
    Boolean mask of the rows belonging to ONE race subgroup (one-hot race columns).

    Each call looks at a single race; races are not merged.
    RACE_1 is the dropped reference category, recovered as "all other race columns
    are 0"; every other race is identified by "that column equals 1".

    Parameters
    ----------
    X : pd.DataFrame containing the one-hot race columns
    race : str
        A single race name, e.g. 'RACE_1' or 'RACE_2'
    all_race_columns : list[str]
        All one-hot race columns (without RACE_1), used to identify RACE_1 (reference)

    Returns
    -------
    pd.Series[bool], index aligned with X
    """
    if race == 'RACE_1':
        return (X[all_race_columns].sum(axis=1) == 0)

    return (X[race] == 1)


# ---------------------------------------------------------------------------
# 5. Full metrics for a single subset (internal helper)
# ---------------------------------------------------------------------------

def _compute_metrics(y_true, y_score, y_pred, thr, J, label):
    """
    Compute the full set of 6 evaluation metrics + confusion matrix for ONE subset
    (Overall, or one race subgroup) and return them as one row dict.

    thr and J are the Youden threshold computed externally on the whole training
    set; they are reused here and NOT re-estimated per subgroup (applying the same
    decision rule to every subgroup is the standard approach in bias analyses).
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

    # AUROC / AUPRC are only meaningful when y_true contains both classes;
    # for tiny subgroups or subgroups with a single class, return NaN instead of raising.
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


# ---------------------------------------------------------------------------
# 6. Entry point: Overall + each race subgroup, full metrics for each
# ---------------------------------------------------------------------------

def evaluate_by_subgroup(y_train, train_score, y_test, test_score,
                          X_test=None, races=None, race_labels=None,
                          all_race_columns=DEFAULT_RACE_COLUMNS):
    """
    For Overall and for each requested race, independently compute the full
    evaluation metrics (AUROC / AUPRC / precision / recall / F1 / F2) and the
    confusion matrix.

    The Youden threshold is computed ONCE on the whole training set and applied to
    the test scores of Overall and of every race subgroup, i.e. everyone gets the
    same decision threshold. This is what makes performance differences between
    subgroups comparable.

    Parameters
    ----------
    y_train, train_score : used to determine the Youden threshold (once, shared by all)
    y_test, test_score   : true labels and model scores of the whole test set
    X_test : pd.DataFrame, optional
        Raw features of the test set (including the one-hot race columns); its index
        must align with y_test. Race subgroup analysis is only done if it is given;
        otherwise only the Overall row is returned.
    races : list[str], optional
        Races to analyze separately, e.g. ['RACE_1', 'RACE_2']. Each race is analyzed
        on its own and races are not merged. If None but X_test is given, all races
        (RACE_1 .. RACE_6) are analyzed.
    race_labels : dict[str, str], optional
        Map internal race codes to readable display names, e.g.
        {'RACE_1': 'White', 'RACE_2': 'Black'}. Races without an entry keep their
        original code (e.g. 'RACE_3').
    all_race_columns : list[str]
        All one-hot race columns (without RACE_1), used to identify RACE_1 (reference)

    Returns
    -------
    list[dict]
        Length = 1 (Overall) + len(races) (if a race analysis is done).
        Each dict is one row with the fields:
        subgroup, n, AUROC, AUPRC, precision, recall, F1, F2, thr, J,
        TP, FN, FP, TN
        It can be passed directly to pd.DataFrame(rows) or merged into a larger
        results list.
    """
    thr, J = youden_threshold(y_train, train_score)

    y_test = np.asarray(y_test)
    test_score = np.asarray(test_score)
    y_pred = (test_score >= thr).astype(int)

    rows = [_compute_metrics(y_test, test_score, y_pred, thr, J, "Overall")]

    if X_test is not None:
        if races is None:
            races = ['RACE_1'] + all_race_columns
        if race_labels is None:
            race_labels = {}

        y_test_s = pd.Series(y_test, index=X_test.index)
        score_s = pd.Series(test_score, index=X_test.index)
        pred_s = pd.Series(y_pred, index=X_test.index)

        for race in races:
            mask = race_subgroup_mask(X_test, race, all_race_columns)
            label = race_labels.get(race, race)
            rows.append(_compute_metrics(
                y_test_s[mask].values, score_s[mask].values, pred_s[mask].values,
                thr, J, label
            ))

    return rows
