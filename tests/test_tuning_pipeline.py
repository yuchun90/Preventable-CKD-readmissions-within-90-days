"""Small end-to-end test of the tuning flow (synthetic data, tiny grids). It does not aim for a good score, only checks that the pieces fit together."""

import json

import numpy as np
import pandas as pd
import pytest

from ckd_pipeline import select_best_params as sbp
from ckd_pipeline import tune_bayesian, tune_grid_search
from ckd_pipeline.config import FEATURE_COLS
from ckd_pipeline.models import get_model, load_best_params

OUTCOME = "Outcome"  # the primary outcome column used for tuning


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(1)
    n = 300
    d = pd.DataFrame({c: rng.integers(0, 2, n) for c in FEATURE_COLS})
    d["AGE"] = rng.integers(18, 90, n)
    d[OUTCOME] = (d["AGE"] + rng.normal(0, 25, n) > 54).astype(int)  # with a little signal
    return d


TINY_GRIDS = {
    "LogisticRegression": {"C": [0.1, 1], "penalty": ["l1", "l2"]},
    "RF": {"n_estimators": [10], "max_depth": [3]},
}


def test_grid_search_writes_rows_and_resumes(df, tmp_path):
    out = tmp_path / "grid.csv"
    res = tune_grid_search.main(outcomes=[OUTCOME], models=["LogisticRegression", "RF"],
                                n_seeds=2, output_csv=out, df=df, param_grids=TINY_GRIDS, n_jobs=1)
    assert len(res) == 4  # 2 seeds x 2 models
    assert set(res["method"]) == {"grid"}
    assert res["AUROC"].between(0, 1).all()
    # best_params is JSON and has no clf__ prefix
    for s in res["best_params"]:
        assert all(not k.startswith("clf__") for k in json.loads(s))

    # run again: completed (outcome, seed) pairs are skipped, no new rows
    res2 = tune_grid_search.main(outcomes=[OUTCOME], models=["LogisticRegression", "RF"],
                                 n_seeds=2, output_csv=out, df=df, param_grids=TINY_GRIDS, n_jobs=1)
    assert len(res2) == 4


def test_resume_fills_in_models_missing_from_an_earlier_partial_run(df, tmp_path):
    out = tmp_path / "grid.csv"
    # first run: only LogisticRegression (e.g. a quick trial with --models)
    tune_grid_search.main(outcomes=[OUTCOME], models=["LogisticRegression"], n_seeds=2,
                          output_csv=out, df=df, param_grids=TINY_GRIDS, n_jobs=1)
    # second run: all models; the seeds are "done" for LR but RF is still missing
    res = tune_grid_search.main(outcomes=[OUTCOME], models=["LogisticRegression", "RF"], n_seeds=2,
                                output_csv=out, df=df, param_grids=TINY_GRIDS, n_jobs=1)
    assert len(res) == 4
    assert res.groupby("model")["seed"].apply(lambda s: sorted(s)).to_dict() == {
        "LogisticRegression": [0, 1], "RF": [0, 1]}


def test_bayesian_writes_rows(df, tmp_path):
    out = tmp_path / "bayes.csv"
    res = tune_bayesian.main(outcomes=[OUTCOME], models=["KNN", "LogisticRegression"],
                             n_seeds=1, n_trials=2, output_csv=out, df=df)
    assert len(res) == 2
    assert set(res["method"]) == {"bayesian"}
    assert res["best_score_cv"].between(0, 1).all()


def test_select_best_picks_highest_auroc_across_methods():
    results = pd.DataFrame([
        {"outcome": OUTCOME, "model": "RF", "method": "grid", "seed": 0, "AUROC": 0.70,
         "best_params": json.dumps({"n_estimators": 100})},
        {"outcome": OUTCOME, "model": "RF", "method": "bayesian", "seed": 3, "AUROC": 0.75,
         "best_params": json.dumps({"n_estimators": 250})},
        {"outcome": OUTCOME, "model": "KNN", "method": "grid", "seed": 1, "AUROC": 0.60,
         "best_params": json.dumps({"n_neighbors": 10})},
        {"outcome": "Outcome_ED", "model": "RF", "method": "grid", "seed": 0, "AUROC": 0.99,
         "best_params": json.dumps({"n_estimators": 999})},
    ])
    sel = sbp.select_best(results, [OUTCOME])
    rf = sel[sel["model"] == "RF"].iloc[0]
    assert rf["method"] == "bayesian" and rf["seed"] == 3
    assert len(sel) == 2  # Outcome_ED is outside the requested outcomes


def test_select_best_rejects_empty_selection():
    results = pd.DataFrame([{"outcome": "A", "model": "RF", "AUROC": 0.5, "best_params": "{}"}])
    with pytest.raises(ValueError):
        sbp.select_best(results, ["B"])


def test_full_flow_tune_select_then_load(df, tmp_path):
    grid_csv, bayes_csv = tmp_path / "g.csv", tmp_path / "b.csv"
    tune_grid_search.main(outcomes=[OUTCOME], models=["LogisticRegression", "RF"], n_seeds=2,
                          output_csv=grid_csv, df=df, param_grids=TINY_GRIDS, n_jobs=1)
    tune_bayesian.main(outcomes=[OUTCOME], models=["LogisticRegression", "RF"], n_seeds=1,
                       n_trials=2, output_csv=bayes_csv, df=df)

    best_dir = tmp_path / "best_params"
    summary = tmp_path / "summary.csv"
    sbp.main(outcomes=[OUTCOME], result_paths=[grid_csv, bayes_csv],
             tuning_dir=best_dir, summary_path=summary)

    # default: one shared <model>.json, no per-outcome sub-folder
    assert (best_dir / "LogisticRegression.json").exists()
    assert (best_dir / "RF.json").exists()
    assert not (best_dir / OUTCOME).exists()
    assert len(pd.read_csv(summary)) == 2

    # the evaluation side can load the params and build / fit a model directly
    # any other outcome (e.g. Outcome_ED) falls back to the shared file
    params = load_best_params("LogisticRegression", tuning_dir=best_dir, outcome="Outcome_ED")
    model = get_model("LogisticRegression", params=params)
    model.fit(df[FEATURE_COLS], df[OUTCOME])


def test_per_outcome_option_writes_subfolders(tmp_path):
    results = pd.DataFrame([
        {"outcome": "A", "model": "RF", "method": "grid", "seed": 0, "AUROC": 0.7,
         "best_params": json.dumps({"n_estimators": 1})},
        {"outcome": "B", "model": "RF", "method": "grid", "seed": 0, "AUROC": 0.8,
         "best_params": json.dumps({"n_estimators": 2})},
    ])
    selected = sbp.select_best(results, ["A", "B"])
    with pytest.raises(ValueError):
        sbp.write_best_params(selected, tmp_path)  # would overwrite the same RF.json
    sbp.write_best_params(selected, tmp_path, per_outcome=True)
    assert json.loads((tmp_path / "A" / "RF.json").read_text()) == {"n_estimators": 1}
    assert json.loads((tmp_path / "B" / "RF.json").read_text()) == {"n_estimators": 2}
