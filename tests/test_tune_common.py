import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ckd_pipeline.config import FEATURE_COLS
from ckd_pipeline.tune_common import (
    PIPE_STEP, append_rows, completed_keys, params_to_json, split_for_seed,
    strip_step_prefix, with_scaler,
)


def make_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 2, n) for c in FEATURE_COLS})
    df["AGE"] = rng.integers(18, 90, n)
    df["Outcome_SID"] = rng.integers(0, 2, n)
    return df


def test_with_scaler_puts_standardization_before_model():
    pipe = with_scaler(LogisticRegression())
    assert [name for name, _ in pipe.steps] == ["scaler", PIPE_STEP]
    assert isinstance(pipe.steps[0][1], StandardScaler)


def test_strip_step_prefix():
    assert strip_step_prefix({"clf__C": 1, "clf__penalty": "l1"}) == {"C": 1, "penalty": "l1"}
    assert strip_step_prefix({"C": 1}) == {"C": 1}


def test_params_to_json_handles_numpy_types():
    s = params_to_json({"n": np.int64(3), "lr": np.float64(0.5), "w": "distance"})
    assert json.loads(s) == {"n": 3, "lr": 0.5, "w": "distance"}


def test_split_is_deterministic_and_stratified():
    df = make_df(400)
    a = split_for_seed(df, "Outcome_SID", 3)
    b = split_for_seed(df, "Outcome_SID", 3)
    assert a[0].index.equals(b[0].index)
    X_train, X_test, y_train, y_test = a
    assert len(X_test) == 80 and len(X_train) == 320
    assert abs(y_train.mean() - y_test.mean()) < 0.02
    c = split_for_seed(df, "Outcome_SID", 4)
    assert not a[0].index.equals(c[0].index)


class TestResume:

    def test_missing_file_means_nothing_done(self, tmp_path):
        assert completed_keys(tmp_path / "nope.csv") == set()

    def test_append_then_completed_keys(self, tmp_path):
        f = tmp_path / "sub" / "r.csv"
        append_rows(f, [{"outcome": "Outcome_SID", "seed": 0, "model": "RF"},
                        {"outcome": "Outcome_SID", "seed": 0, "model": "KNN"}])
        append_rows(f, [{"outcome": "Outcome_ED", "seed": 1, "model": "RF"}])
        assert completed_keys(f) == {("Outcome_SID", 0, "RF"), ("Outcome_SID", 0, "KNN"),
                                  ("Outcome_ED", 1, "RF")}
        # header is written only once
        assert len(pd.read_csv(f)) == 3

    def test_unreadable_file_is_treated_as_nothing_done(self, tmp_path):
        f = tmp_path / "broken.csv"
        f.write_text("no_such_columns\n1\n")
        assert completed_keys(f) == set()


def test_split_gives_clear_error_when_outcome_column_missing():
    import pytest
    df = make_df(100)
    with pytest.raises(KeyError, match="Outcome column 'Outcome'"):
        split_for_seed(df, "Outcome", 0)
