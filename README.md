# CKD Preventable Admissions — ML Pipeline

Machine-learning pipeline for predicting preventable admissions in patients with chronic kidney disease (CKD). Target journal: JAMIA Open.

## Outcomes

**Outcome: readmission within 90 days.**

The data contains several outcome columns:

| Column | Meaning |
|---|---|
| `Outcome` | Primary outcome: readmission within 90 days. Hyperparameters are tuned on this column. |
| `Outcome_SID` | Outcome defined as an inpatient hospitalization (readmission), i.e. the event is observed in the inpatient data. |
| `Outcome_ED` | Outcome defined as an emergency department (ED) visit. |
| `Outcome_6m`, `Outcome_1y` | The same outcome as `Outcome`, but observed over a 6-month / 1-year window instead of 90 days. |

Hyperparameters are tuned **once**, on the primary `Outcome` column, and the resulting best parameters are shared by every outcome that is evaluated (`Outcome_SID`, `Outcome_ED`, `Outcome_6m`, `Outcome_1y`). Bootstrap evaluation is then run separately for each outcome column listed in `OUTCOME_COLS`.

## Architecture

```
src/ckd_pipeline/
├── config.py               # data paths, feature columns, race groups, outcome columns
├── metrics.py              # evaluation metrics (confusion-matrix metrics, bootstrap CI)
├── data_utils.py           # race-subgroup filtering (single interface)
├── models.py               # model definitions shared by tuning and evaluation; reads config/best_params
├── search_spaces.py        # Grid / Bayesian search spaces, number of seeds, CV folds
├── tune_common.py          # shared tuning helpers (split, standardizing pipeline, resumable runs)
├── tune_grid_search.py     # Grid Search tuning
├── tune_bayesian.py        # Bayesian (Optuna) tuning
├── select_best_params.py   # pick the best parameters from the tuning results
├── bootstrap_evaluation.py # core of the 100-split bootstrap evaluation
└── run_bootstrap.py        # main entry point

config/best_params/         # best hyperparameters: <model>.json (shared); <outcome>/<model>.json overrides if present
tests/                      # unit tests
```

This replaces the original flat structure (`LGR_bootstrapping.py`, `RF_KNN_XGBoost_bootstrapping.py`, etc., each standalone with duplicated logic) with a single, testable, reusable pipeline.

## Installation

```bash
pip install -e ".[dev]"
```

## Data path

By default the pipeline reads `data/final_data.csv`. To point it elsewhere, set environment variables:

```bash
export CKD_PROJECT_ROOT=/path/to/project
export CKD_DATA_FILENAME=your_data_file.csv
```

The column used for tuning defaults to `Outcome`; override it with `CKD_TUNING_OUTCOME` if needed.

## Workflow: tune → select best parameters → bootstrap evaluation

```bash
# 1. Run both methods once on the primary Outcome column
#    (10 seeds x 4 models; resumable: re-running skips what is already done)
python -m ckd_pipeline.tune_grid_search
python -m ckd_pipeline.tune_bayesian

# 2. Pool both methods and all seeds; for each model take the run with the highest test AUROC
#    and write it to config/best_params/<model>.json.
#    The selection record is saved to results/tuning/selection_summary.csv
python -m ckd_pipeline.select_best_params

# 3. Bootstrap evaluation loads the shared parameters automatically
#    (<outcome>/<model>.json if present, else <model>.json, else the built-in defaults)
python -m ckd_pipeline.run_bootstrap

# Only some models / outcomes
python -m ckd_pipeline.run_bootstrap --models LogisticRegression RF --outcomes Outcome_SID Outcome_ED
```

Bootstrap results are written to `results/<today's date>/`; each row carries an `outcome` column, so results of different outcomes never overwrite or mix with each other.

Notes:

- Both tuning and evaluation standardize with `StandardScaler`. During tuning the scaler is part of the Pipeline and is fit inside each CV fold, so no validation-fold information leaks.
- Grid and Bayesian use the same protocol (full training set, 3-fold CV, roc_auc), so their results are directly comparable.
- Parameters that are not tuned (e.g. LR `solver`, `class_weight`) are defined only in `models.FIXED_PARAMS` and shared by tuning and evaluation; the json files store only tuned hyperparameters.
- Tuning results live in `results/tuning/` with a fixed, date-free path (resuming depends on it).
- If an outcome ever needs its own parameters, run `python -m ckd_pipeline.select_best_params --outcomes <outcome> --per-outcome` after tuning on that column.

## Adding or changing the evaluated outcomes

`OUTCOME_COLS` in `config.py` lists the outcome columns evaluated by `run_bootstrap`:

```python
OUTCOME_COLS = ["Outcome_SID", "Outcome_ED", "Outcome_6m", "Outcome_1y"]
```

Add a column name to predict another target. The `--outcomes` command-line option overrides the list temporarily.

## Running the tests

```bash
pytest tests/ -v
```

## Methodological note

- No independent external test set is available (the sample size is too small to hold one out),
  so both tuning and evaluation use repeated random 80/20 splits of the same data
  (`random_state=i`, stratified by the outcome).
- Hyperparameters are tuned on seeds 0-9: for each seed, a grid search / Bayesian
  optimization is run with 3-fold CV on the 80% training part, and scored on the 20%
  held-out part. For each model, the parameter set from the seed and method with the
  highest held-out AUROC is selected (both methods and all seeds are pooled).
- The first 10 bootstrap evaluation splits use the same partitions as the tuning seeds, so
  the held-out rows used for selection overlap with the test rows of those splits when the
  evaluated outcome is the tuning outcome. The reported performance should therefore be
  interpreted as internal validation and may be slightly optimistic.

## Next steps

- [ ] Remove the old root-level files (`tuning.py`, `grid_search_tuning.py`, `bayesian_optimization.py`, old `models.py`) with `git rm` once the new pipeline is verified
- [ ] Port `evaluation_bias_measure.py` (fairness analysis)
- [ ] Port the SHAP interpretability module
- [ ] (Backup option) Sensitivity analysis: recompute the bootstrap CIs excluding the first 10 splits (the ones that share partitions with the tuning seeds)
