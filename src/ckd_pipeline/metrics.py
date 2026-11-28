"""
Evaluation metrics: a single implementation.

calculate_additional_metrics and calculate_confidence_interval used to be copied into
both LGR_bootstrapping.py and RF_KNN_XGBoost_bootstrapping.py, and the two copies
computed specificity differently (direct division vs. 1 - fpr). They now live here
once, and unit tests verify the numbers.
"""

from typing import Sequence

import numpy as np
from sklearn.metrics import confusion_matrix


def calculate_additional_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    """Confusion-matrix metrics: FPR, FNR, specificity, and raw TN/FP/FN/TP counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    specificity = 1.0 - fpr if (fp + tn) > 0 else 0.0

    return {
        "fpr": fpr,
        "fnr": fnr,
        "specificity": specificity,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def calculate_confidence_interval(data: Sequence[float], confidence: float = 0.95) -> dict:
    """Descriptive statistics and a percentile-based confidence interval of a bootstrap distribution."""
    data = np.asarray(data)
    alpha = 1 - confidence
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - (alpha / 2)) * 100

    return {
        "mean": float(np.mean(data)),
        "median": float(np.median(data)),
        "std": float(np.std(data)),
        "lower_ci": float(np.percentile(data, lower_percentile)),
        "upper_ci": float(np.percentile(data, upper_percentile)),
        "min": float(np.min(data)),
        "max": float(np.max(data)),
    }
