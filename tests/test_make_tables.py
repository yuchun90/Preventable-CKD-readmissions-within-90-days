import pandas as pd
import pytest

from ckd_pipeline.make_tables import build_metric_table, format_cell, main


def make_ci():
    rows = []
    for outcome in ["Outcome", "Outcome_SID"]:
        for model in ["XGBoost", "LogisticRegression"]:       # deliberately not in canonical order
            for race in ["ALL", "White", "Other", "African American"]:
                for metric, base in [("auroc", 0.78), ("auprc", 0.30)]:
                    rows.append({"outcome": outcome, "model": model, "race": race, "metric": metric,
                                 "mean": base, "median": base, "std": 0.01,
                                 "lower_ci": base - 0.02, "upper_ci": base + 0.02,
                                 "min": 0.0, "max": 1.0})
    return pd.DataFrame(rows)


def test_format_cell():
    assert format_cell(0.7861, 0.7704, 0.8021, 3) == "0.786 (0.770–0.802)"
    assert format_cell(0.5, 0.25, 0.75, 1) == "0.5 (0.2–0.8)"


def test_table_layout_and_order():
    t = build_metric_table(make_ci(), "auroc")
    assert list(t.columns) == ["White", "African American", "Other", "ALL"]
    assert list(t.index) == [("Outcome", "LogisticRegression"), ("Outcome", "XGBoost"),
                             ("Outcome_SID", "LogisticRegression"), ("Outcome_SID", "XGBoost")]
    assert t.loc[("Outcome", "XGBoost"), "ALL"] == "0.780 (0.760–0.800)"


def test_unknown_metric_raises():
    with pytest.raises(ValueError):
        build_metric_table(make_ci(), "nope")


def test_main_writes_one_file_per_metric_and_a_stacked_file(tmp_path):
    src = tmp_path / "ci.csv"
    make_ci().to_csv(src, index=False)
    tables = main(src, metrics=["auroc", "auprc", "not_a_metric"])
    assert set(tables) == {"auroc", "auprc"}               # unknown metric is skipped, not fatal
    out = tmp_path / "tables"
    assert (out / "auroc.csv").exists() and (out / "auprc.csv").exists()
    stacked = pd.read_csv(out / "all_metrics.csv")
    assert set(stacked["metric"]) == {"auroc", "auprc"}
    assert len(stacked) == 2 * 4                            # 2 metrics x (2 outcomes x 2 models)


def test_main_fails_clearly_when_no_requested_metric_exists(tmp_path):
    src = tmp_path / "ci.csv"
    make_ci().to_csv(src, index=False)
    with pytest.raises(ValueError):
        main(src, metrics=["nope"])
