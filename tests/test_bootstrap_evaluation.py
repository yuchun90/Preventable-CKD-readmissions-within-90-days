"""Small end-to-end test of the bootstrap evaluation: checks the whole flow still works after the get_model rewrite."""

import numpy as np
import pandas as pd
import pytest

from ckd_pipeline.bootstrap_evaluation import evaluate_100_splits
from ckd_pipeline.config import FEATURE_COLS
from ckd_pipeline.models import MODEL_NAMES


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(42)
    n = 400
    d = pd.DataFrame({c: rng.integers(0, 2, n) for c in FEATURE_COLS})
    d["AGE"] = rng.integers(18, 90, n)
    d["Outcome_SID"] = rng.integers(0, 2, n)
    d["Outcome_ED"] = rng.integers(0, 2, n)
    return d


@pytest.mark.parametrize("model_type", MODEL_NAMES)
def test_every_model_runs_and_reports_both_threshold_sets(df, model_type):
    result_df, ci = evaluate_100_splits(
        model_type, "RACE_2", "African American", df, target_col="Outcome_SID",
        n_splits=3, verbose=False
    )
    assert len(result_df) == 3
    # both default (0.5) and optimal-threshold metrics are present
    for col in ("auroc", "auprc", "specificity", "specificity_optimal",
                "f2_score", "f2_score_optimal", "outcome"):
        assert col in result_df.columns
    assert "auroc" in ci and "specificity_optimal" in ci


def test_target_col_is_recorded(df):
    result_df, _ = evaluate_100_splits(
        "LogisticRegression", None, "ALL", df, target_col="Outcome_ED", n_splits=2, verbose=False
    )
    assert set(result_df["outcome"]) == {"Outcome_ED"}
