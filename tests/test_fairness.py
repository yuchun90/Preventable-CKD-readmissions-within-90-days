import numpy as np
import pandas as pd
import pytest

from ckd_pipeline.config import FEATURE_COLS
from ckd_pipeline.fairness import (
    compute_subgroup_metrics, confusion_counts, evaluate_by_subgroup, f2_score, youden_threshold,
)
from ckd_pipeline.fairness_evaluation import evaluate_fairness_splits, summarize_fairness


class TestYouden:

    def test_perfect_separation(self):
        y = [0, 0, 0, 1, 1, 1]
        score = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        thr, J = youden_threshold(y, score)
        assert J == pytest.approx(1.0)
        assert thr == pytest.approx(0.7)  # lowest score that still catches every positive

    def test_known_case(self):
        # positives: 0.5, 0.9, 0.4 ; negatives: 0.1, 0.6, 0.2
        # thr 0.9: J=1/3 ; thr 0.5: TPR=2/3, FPR=1/3 -> J=1/3 ; thr 0.4: TPR=1, FPR=1/3 -> J=2/3 (best)
        y = [0, 0, 1, 0, 1, 1]
        score = [0.1, 0.6, 0.5, 0.2, 0.9, 0.4]
        thr, J = youden_threshold(y, score)
        assert thr == pytest.approx(0.4)
        assert J == pytest.approx(2 / 3)


def test_confusion_counts_single_class_keeps_layout():
    # only negatives in the subgroup: still a full 4-cell result, no crash
    c = confusion_counts([0, 0, 0], [0, 1, 0])
    assert c == {"TP": 0, "FN": 0, "FP": 1, "TN": 2}


def test_f2_weights_recall():
    y_true = [1, 1, 1, 1, 0, 0]
    high_recall = [1, 1, 1, 1, 1, 1]   # recall 1, precision 4/6
    high_precision = [1, 0, 0, 0, 0, 0]  # recall 1/4, precision 1
    assert f2_score(y_true, high_recall) > f2_score(y_true, high_precision)


class TestSubgroupMetrics:

    def test_empty_subset_returns_nan_metrics(self):
        row = compute_subgroup_metrics(np.array([]), np.array([]), np.array([]), 0.5, 0.1, "X")
        assert row["n"] == 0 and np.isnan(row["AUROC"]) and row["TP"] == 0

    def test_single_class_subset_has_nan_auc_but_counts(self):
        y = np.array([1, 1, 1])
        row = compute_subgroup_metrics(y, np.array([0.9, 0.8, 0.2]), np.array([1, 1, 0]), 0.5, 0.1, "X")
        assert np.isnan(row["AUROC"]) and np.isnan(row["AUPRC"])
        assert row["TP"] == 2 and row["FN"] == 1


def make_df(n=500, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({c: rng.integers(0, 2, n) for c in FEATURE_COLS})
    d["AGE"] = rng.integers(18, 90, n)
    d["Outcome_SID"] = (d["AGE"] + rng.normal(0, 25, n) > 54).astype(int)
    return d


class TestEvaluateBySubgroup:

    def _setup(self):
        df = make_df(600, seed=3)
        X_train, X_test = df[FEATURE_COLS].iloc[:400], df[FEATURE_COLS].iloc[400:]
        y_train, y_test = df["Outcome_SID"].iloc[:400], df["Outcome_SID"].iloc[400:]
        rng = np.random.default_rng(1)
        train_score = rng.random(400)
        test_score = rng.random(200)
        return y_train, train_score, y_test, test_score, X_test, X_train

    def _run(self, mode):
        y_train, train_score, y_test, test_score, X_test, X_train = self._setup()
        return evaluate_by_subgroup(y_train, train_score, y_test, test_score, X_test,
                                    X_train=X_train, threshold_mode=mode)

    def test_one_row_per_group(self):
        rows = self._run("train_group")
        assert [r["subgroup"] for r in rows] == ["White", "African American", "Other", "ALL"]

    def test_train_all_shares_one_threshold(self):
        rows = self._run("train_all")
        assert len({r["thr"] for r in rows}) == 1
        y_train, train_score, *_ = self._setup()
        assert rows[0]["thr"] == youden_threshold(y_train, train_score)[0]

    def test_train_group_gives_each_group_its_own_threshold_from_training_rows(self):
        y_train, train_score, y_test, test_score, X_test, X_train = self._setup()
        rows = evaluate_by_subgroup(y_train, train_score, y_test, test_score, X_test,
                                    X_train=X_train, threshold_mode="train_group")
        assert len({r["thr"] for r in rows}) > 1
        # African American = RACE_2 == 1 : recompute the expected threshold by hand
        m = (X_train["RACE_2"] == 1).values
        expected, _ = youden_threshold(y_train.values[m], train_score[m])
        aa = next(r for r in rows if r["subgroup"] == "African American")
        assert aa["thr"] == expected and aa["thr_source"] == "train_group"

    def test_test_group_uses_the_subgroups_own_test_rows(self):
        y_train, train_score, y_test, test_score, X_test, X_train = self._setup()
        rows = evaluate_by_subgroup(y_train, train_score, y_test, test_score, X_test,
                                    threshold_mode="test_group")
        m = (X_test["RACE_2"] == 1).values
        expected, _ = youden_threshold(y_test.values[m], test_score[m])
        aa = next(r for r in rows if r["subgroup"] == "African American")
        assert aa["thr"] == expected and aa["thr_source"] == "test_group"

    def test_all_group_counts_match_test_set(self):
        overall = self._run("train_group")[-1]
        assert overall["n"] == 200
        assert overall["TP"] + overall["FN"] + overall["FP"] + overall["TN"] == 200

    def test_single_class_group_falls_back_and_is_marked(self):
        y_train, train_score, y_test, test_score, X_test, X_train = self._setup()
        y_train = y_train.copy()
        y_train[X_train["RACE_2"] == 1] = 0   # African American training rows: only negatives
        rows = evaluate_by_subgroup(y_train, train_score, y_test, test_score, X_test,
                                    X_train=X_train, threshold_mode="train_group")
        aa = next(r for r in rows if r["subgroup"] == "African American")
        assert aa["thr_source"] == "fallback_train_all"
        assert aa["thr"] == youden_threshold(y_train, train_score)[0]

    def test_invalid_mode_and_missing_x_train(self):
        y_train, train_score, y_test, test_score, X_test, X_train = self._setup()
        with pytest.raises(ValueError):
            evaluate_by_subgroup(y_train, train_score, y_test, test_score, X_test, threshold_mode="nope")
        with pytest.raises(ValueError):
            evaluate_by_subgroup(y_train, train_score, y_test, test_score, X_test,
                                 threshold_mode="train_group")


class TestFairnessEvaluation:

    def test_runs_and_summarizes(self):
        df = make_df(500)
        res = evaluate_fairness_splits("LogisticRegression", df, target_col="Outcome_SID",
                                       n_splits=3, verbose=False)
        assert len(res) == 3 * 4   # splits x subgroups
        assert set(res["subgroup"]) == {"White", "African American", "Other", "ALL"}
        assert set(res["outcome"]) == {"Outcome_SID"}
        assert set(res["threshold_mode"]) == {"train_group"}
        summary = summarize_fairness(res)
        assert {"mean", "lower_ci", "upper_ci", "metric", "subgroup"} <= set(summary.columns)
        assert summary["lower_ci"].le(summary["upper_ci"]).all()
