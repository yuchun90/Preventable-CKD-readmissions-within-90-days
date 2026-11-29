import numpy as np
import pandas as pd
import pytest

from ckd_pipeline.bootstrap_evaluation import evaluate_100_splits
from ckd_pipeline.config import FEATURE_COLS
from ckd_pipeline.shap_analysis import (
    check_matches_logged_auroc, comparison_table, display_columns, find_representative_split,
    importance_table, positive_class_values, retrain_for_split,
)

OUTCOME = "Outcome_SID"


def make_df(n=500, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({c: rng.integers(0, 2, n) for c in FEATURE_COLS})
    d["AGE"] = rng.integers(18, 90, n)
    d[OUTCOME] = (d["AGE"] + rng.normal(0, 25, n) > 54).astype(int)
    return d


class TestRepresentativeSplit:

    def _results(self):
        return pd.DataFrame({
            "model": ["RF"] * 5 + ["KNN"] * 5,
            "race": ["ALL"] * 10,
            "outcome": [OUTCOME] * 10,
            "split_id": [1, 2, 3, 4, 5] * 2,
            "auroc": [0.70, 0.74, 0.76, 0.80, 0.72] + [0.1, 0.2, 0.3, 0.4, 0.5],
        })

    def test_picks_split_closest_to_median_and_maps_to_random_state(self):
        rep = find_representative_split(self._results(), "RF", OUTCOME)
        # median of [0.70, 0.74, 0.76, 0.80, 0.72] is 0.74 -> split 2 -> random_state 1
        assert rep["split_id"] == 2 and rep["random_state"] == 1
        assert rep["auroc"] == pytest.approx(0.74) and rep["median_auroc"] == pytest.approx(0.74)

    def test_only_looks_at_the_requested_model_race_and_outcome(self):
        res = self._results()
        other = res.assign(outcome="Outcome_ED", auroc=0.99)
        both = pd.concat([res, other], ignore_index=True)
        assert find_representative_split(both, "RF", OUTCOME)["split_id"] == 2
        with pytest.raises(ValueError):
            find_representative_split(res, "XGBoost", OUTCOME)
        with pytest.raises(ValueError):
            find_representative_split(res, "RF", OUTCOME, race="White")


class TestRebuildMatchesBootstrap:

    @pytest.mark.parametrize("model_type", ["LogisticRegression", "RF"])
    def test_rebuilt_model_reproduces_the_logged_auroc(self, model_type):
        """The explained model must be the evaluated model of that split."""
        df = make_df()
        res, _ = evaluate_100_splits(model_type, None, "ALL", df, target_col=OUTCOME,
                                     n_splits=4, verbose=False)
        rep = find_representative_split(res, model_type, OUTCOME)
        fit = retrain_for_split(df, model_type, OUTCOME, rep["random_state"])
        ok, auroc = check_matches_logged_auroc(fit["model"], fit["X_test_scaled"], fit["y_test"],
                                               rep["auroc"])
        assert ok, f"rebuilt AUROC {auroc} != logged {rep['auroc']}"


class TestShapHelpers:

    def test_positive_class_values_handles_all_output_layouts(self):
        a = np.arange(12, dtype=float).reshape(3, 4)
        b = a + 100
        assert np.array_equal(positive_class_values([a, b]), b)                   # list of classes
        assert np.array_equal(positive_class_values(np.stack([a, b])), b)         # (classes, n, p)
        assert np.array_equal(positive_class_values(np.stack([a, b], axis=2)), b)  # (n, p, classes)
        assert np.array_equal(positive_class_values(a), a)                        # already 2D
        with pytest.raises(ValueError):
            positive_class_values(np.zeros((3, 4, 5)))

    def test_display_columns_renames_known_features_only(self):
        assert display_columns(["AGE", "FEMALE", "not_a_feature"]) == ["Age", "Gender", "not_a_feature"]

    def test_importance_table_sorted_by_mean_abs_shap(self):
        vals = np.array([[1.0, -3.0, 0.5], [-1.0, 3.0, 0.5]])
        t = importance_table(vals, ["a", "b", "c"])
        assert t["feature"].tolist() == ["b", "a", "c"]
        assert t["mean_abs_shap"].tolist() == [3.0, 1.0, 0.5]

    def test_comparison_table_fills_every_model_for_the_union_of_top_features(self):
        t1 = pd.DataFrame({"feature": ["a", "b", "c"], "mean_abs_shap": [0.9, 0.5, 0.1]})
        t2 = pd.DataFrame({"feature": ["c", "a", "b"], "mean_abs_shap": [0.8, 0.4, 0.2]})
        comp = comparison_table({"M1": t1, "M2": t2}, top_n=1)
        # top-1 of M1 is 'a', of M2 is 'c'; both models report both features, no NaN gaps
        assert set(comp.index) == {"a", "c"} and not comp.isna().any().any()
        assert comp.loc["a", "M2"] == pytest.approx(0.4) and comp.loc["c", "M1"] == pytest.approx(0.1)
        assert comp.index[0] == "a"       # ordered by the largest importance of any model (0.9)


class TestWithShapInstalled:

    @pytest.fixture(autouse=True)
    def _need_shap(self):
        pytest.importorskip("shap")

    def test_logistic_regression_shap_values_add_up_to_the_log_odds(self):
        from ckd_pipeline.shap_analysis import compute_shap_values
        df = make_df(400)
        fit = retrain_for_split(df, "LogisticRegression", OUTCOME, 0)
        values, X_df = compute_shap_values("LogisticRegression", fit["model"], fit["X_train_scaled"],
                                           fit["X_test_scaled"], n_samples=50, verbose=False)
        assert values.shape == (50, len(FEATURE_COLS)) and list(X_df.columns)[0] == "Age"
        # SHAP additivity: base value + sum of contributions = model output (log-odds)
        model = fit["model"]
        base = float(model.decision_function(fit["X_train_scaled"]).mean())
        out = model.decision_function(X_df.to_numpy())
        assert np.allclose(values.sum(axis=1) + base, out, atol=1e-6)

    @pytest.mark.parametrize("model_type", ["RF", "XGBoost"])
    def test_tree_models_return_2d_values_for_the_positive_class(self, model_type):
        from ckd_pipeline.shap_analysis import compute_shap_values
        df = make_df(300)
        fit = retrain_for_split(df, model_type, OUTCOME, 0)
        values, X_df = compute_shap_values(model_type, fit["model"], fit["X_train_scaled"],
                                           fit["X_test_scaled"], n_samples=20, verbose=False)
        assert values.shape == (20, len(FEATURE_COLS)) and np.isfinite(values).all()

    def test_chunked_tree_shap_equals_unchunked(self):
        from ckd_pipeline.shap_analysis import compute_shap_values
        df = make_df(300)
        fit = retrain_for_split(df, "RF", OUTCOME, 0)
        kwargs = dict(n_samples=40, verbose=False)
        one, _ = compute_shap_values("RF", fit["model"], fit["X_train_scaled"], fit["X_test_scaled"],
                                     chunk_size=1000, **kwargs)
        many, _ = compute_shap_values("RF", fit["model"], fit["X_train_scaled"], fit["X_test_scaled"],
                                      chunk_size=7, **kwargs)
        assert one.shape == many.shape == (40, len(FEATURE_COLS))
        assert np.allclose(one, many)

    def test_run_shap_writes_tables_and_figures(self, tmp_path):
        pytest.importorskip("matplotlib")
        from ckd_pipeline.shap_analysis import run_shap
        df = make_df(300)
        res = pd.concat([
            evaluate_100_splits(m, None, "ALL", df, target_col=OUTCOME, n_splits=3, verbose=False)[0]
            for m in ["LogisticRegression", "RF"]
        ], ignore_index=True)
        out = run_shap(df, res, OUTCOME, model_types=["LogisticRegression", "RF"], top_n=5,
                       n_samples=30, output_dir=tmp_path, verbose=False)
        assert set(out) == {"LogisticRegression", "RF"}
        for name in ["shap_importance_LogisticRegression.csv", "shap_importance_RF.csv",
                     "shap_comparison.csv", "representative_splits.csv",
                     "shap_beeswarm_RF.png", "shap_bar_RF.png", "shap_comparison_all_models.png"]:
            assert (tmp_path / name).exists(), name
        assert pd.read_csv(tmp_path / "representative_splits.csv")["matches_logged_auroc"].all()
