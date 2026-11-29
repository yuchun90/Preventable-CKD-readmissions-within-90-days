"""
SHAP feature-importance analysis for a representative model of each algorithm.

Ported from the legacy SHAP_code.py. Workflow:
  1. From the bootstrap results, pick the split whose AUROC is closest to the median
     (the "representative" split) for each model.
  2. Rebuild exactly the model evaluated in that split: the same train/test partition
     (random_state = split_id - 1), the same scaler and the SAME hyperparameters as the
     bootstrap evaluation (config/best_params + models.FIXED_PARAMS).
  3. Compute SHAP values on (a sample of) that split's test set.
  4. Save beeswarm and bar plots, a feature-importance table per model, and a comparison
     plot across models.

Differences from the legacy script (on purpose):
  - Hyperparameters are no longer typed in by hand. The legacy script explained models with
    hand-copied parameters, a smaller RF (100 trees, depth 8) and an LR without
    class_weight='balanced', i.e. NOT the models that were evaluated. Now the explained
    model is the evaluated model.
  - The logistic-regression explainer uses the whole training set as its background; shap's
    default silently subsamples it to 100 rows, which shifts the baseline slightly and makes
    the values depend on that random subsample.
  - SHAP values are exact by default. The legacy script used approximate=True, which is the
    Saabas approximation, not Shapley values. Pass --approximate to get it back (faster).
  - The comparison plot uses each model's importance for every feature shown, instead of
    leaving a gap where a feature was not in that model's own top N.
  - No hard-coded paths, no plt.show(), no shap.initjs().

Usage:
    python -m ckd_pipeline.shap_analysis --results results/<date>/bootstrap_100splits_results.csv \\
        --outcome Outcome [--models LogisticRegression RF XGBoost] [--top-n 10]
        [--n-samples 500] [--approximate] [--output-dir results/shap]

Needs: pip install -e ".[shap]"
"""

import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import DATA_FILE, FEATURE_COLS, TEST_SIZE
from .feature_names import FEATURE_DISPLAY_NAMES
from .models import get_model

DEFAULT_MODELS = ["LogisticRegression", "RF", "XGBoost"]
TREE_MODELS = ("RF", "XGBoost")


# ---------------------------------------------------------------------------
# Step 1: representative split
# ---------------------------------------------------------------------------
def find_representative_split(results: pd.DataFrame, model_type: str, outcome: Optional[str] = None,
                              race: str = "ALL") -> Dict:
    """
    The split whose AUROC is closest to the median AUROC over all splits, for one model
    (and one outcome / race group of the bootstrap results). Ties: the earliest split.

    Returns split_id, random_state (= split_id - 1, as used by bootstrap_evaluation),
    the AUROC of that split and the median AUROC.
    """
    subset = results[(results["model"] == model_type) & (results["race"] == race)]
    if outcome is not None and "outcome" in subset.columns:
        subset = subset[subset["outcome"] == outcome]
    if subset.empty:
        raise ValueError(f"No bootstrap rows for model={model_type!r}, race={race!r}, outcome={outcome!r}")

    subset = subset.sort_values("split_id")
    median_auroc = subset["auroc"].median()
    row = subset.loc[(subset["auroc"] - median_auroc).abs().idxmin()]
    split_id = int(row["split_id"])
    return {"split_id": split_id, "random_state": split_id - 1,
            "auroc": float(row["auroc"]), "median_auroc": float(median_auroc)}


# ---------------------------------------------------------------------------
# Step 2: rebuild the evaluated model of that split
# ---------------------------------------------------------------------------
def retrain_for_split(df: pd.DataFrame, model_type: str, outcome: str, random_state: int,
                      feature_cols: Sequence[str] = FEATURE_COLS) -> Dict:
    """Same partition, scaling and hyperparameters as bootstrap_evaluation for that split."""
    X, y = df[list(feature_cols)], df[outcome]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = get_model(model_type, outcome=outcome)
    model.fit(X_train_scaled, y_train)
    return {"model": model, "scaler": scaler, "X_train_scaled": X_train_scaled,
            "X_test_scaled": X_test_scaled, "y_test": y_test}


def check_matches_logged_auroc(model, X_test_scaled, y_test, logged_auroc: float,
                               tol: float = 1e-6) -> Tuple[bool, float]:
    """Does the rebuilt model reproduce the AUROC recorded in the bootstrap results?"""
    from sklearn.metrics import roc_auc_score
    auroc = float(roc_auc_score(y_test, model.predict_proba(X_test_scaled)[:, 1]))
    return abs(auroc - logged_auroc) <= tol, auroc


# ---------------------------------------------------------------------------
# Step 3: SHAP values
# ---------------------------------------------------------------------------
def positive_class_values(shap_values) -> np.ndarray:
    """Reduce whatever a SHAP explainer returns to a (n_samples, n_features) array for class 1."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])
    sv = np.asarray(shap_values)
    if sv.ndim == 3:
        if sv.shape[2] == 2:       # (n_samples, n_features, n_classes)
            return sv[:, :, 1]
        if sv.shape[0] == 2:       # (n_classes, n_samples, n_features)
            return sv[1]
        raise ValueError(f"Unexpected SHAP output shape {sv.shape}")
    return sv


def display_columns(feature_cols: Sequence[str]) -> List[str]:
    return [FEATURE_DISPLAY_NAMES.get(c, c) for c in feature_cols]


def compute_shap_values(model_type: str, model, X_train_scaled, X_test_scaled,
                        feature_cols: Sequence[str] = FEATURE_COLS, n_samples: int = 500,
                        approximate: bool = False, seed: int = 42,
                        verbose: bool = True, chunk_size: int = 50) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    SHAP values of the positive class for (a random sample of) the test set.
    Tree models (RF, XGBoost) use TreeExplainer; logistic regression uses LinearExplainer
    with the training set as background. Returns (values, the explained rows as a DataFrame
    with display column names).

    Tree models are explained in chunks of `chunk_size` rows and the progress is printed, so a
    slow run (e.g. a large random forest) can be told apart from a hung one. Rows are
    independent, so chunking does not change the values.
    """
    import shap

    cols = display_columns(feature_cols)
    X_test_df = pd.DataFrame(X_test_scaled, columns=cols)
    X_train_df = pd.DataFrame(X_train_scaled, columns=cols)
    if n_samples and len(X_test_df) > n_samples:
        X_test_df = X_test_df.sample(n=n_samples, random_state=seed).reset_index(drop=True)
        if verbose:
            print(f"  Sampled {n_samples} test rows for the SHAP computation")

    start = time.time()
    if model_type in TREE_MODELS:
        explainer = shap.TreeExplainer(model)
        parts = []
        for lo in range(0, len(X_test_df), chunk_size):
            chunk = X_test_df.iloc[lo:lo + chunk_size]
            parts.append(positive_class_values(explainer.shap_values(chunk, approximate=approximate)))
            if verbose:
                done = min(lo + chunk_size, len(X_test_df))
                print(f"  [{model_type}] SHAP {done}/{len(X_test_df)} rows ({time.time() - start:.0f} s)",
                      flush=True)
        values = np.vstack(parts)
    elif model_type == "LogisticRegression":
        # By default shap silently subsamples the background to 100 rows; use the whole
        # training set so the baseline is the exact training mean and nothing is random.
        masker = shap.maskers.Independent(X_train_df, max_samples=len(X_train_df))
        explainer = shap.LinearExplainer(model, masker)
        values = explainer.shap_values(X_test_df)
    else:
        raise ValueError(f"SHAP is not set up for model_type={model_type!r}")
    if verbose:
        print(f"  SHAP computation time: {time.time() - start:.1f} s")

    return positive_class_values(values), X_test_df


# ---------------------------------------------------------------------------
# Step 4: tables and figures
# ---------------------------------------------------------------------------
def importance_table(shap_values: np.ndarray, columns: Sequence[str]) -> pd.DataFrame:
    """Mean |SHAP| per feature, sorted descending."""
    return (pd.DataFrame({"feature": list(columns),
                          "mean_abs_shap": np.abs(shap_values).mean(axis=0)})
            .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))


def comparison_table(importance_by_model: Dict[str, pd.DataFrame], top_n: int = 10) -> pd.DataFrame:
    """
    Mean |SHAP| of every model for the union of the models' top-N features
    (rows ordered by the largest importance of any model).
    """
    series = {m: t.set_index("feature")["mean_abs_shap"] for m, t in importance_by_model.items()}
    union = list(dict.fromkeys(f for t in importance_by_model.values() for f in t["feature"].head(top_n)))
    table = pd.DataFrame({m: s.reindex(union) for m, s in series.items()})
    return table.loc[table.max(axis=1).sort_values(ascending=False).index]


def plot_shap_summary(model_type: str, shap_values: np.ndarray, X_df: pd.DataFrame,
                      output_dir, top_n: int = 10) -> Tuple[Path, Path]:
    """Save the beeswarm and bar plots; return their paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_df, max_display=top_n, show=False, plot_type="dot")
    plt.title(f"SHAP Beeswarm — {model_type}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    beeswarm = output_dir / f"shap_beeswarm_{model_type}.png"
    plt.savefig(beeswarm, dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(shap_values, X_df, max_display=top_n, show=False, plot_type="bar")
    plt.title(f"SHAP Bar — {model_type}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    bar = output_dir / f"shap_bar_{model_type}.png"
    plt.savefig(bar, dpi=300, bbox_inches="tight")
    plt.close()
    return beeswarm, bar


def plot_comparison(table: pd.DataFrame, output_path, top_n: int = 10) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 7))
    table.plot(kind="bar", ax=ax, width=0.7)
    ax.set_title(f"Top {top_n} Feature Importance Comparison", fontsize=13, fontweight="bold")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Mean |SHAP|")
    ax.tick_params(axis="x", rotation=45, labelsize=9)
    ax.legend(title="Model", fontsize=10)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run_shap(df: pd.DataFrame, results: pd.DataFrame, outcome: str,
             model_types: Sequence[str] = DEFAULT_MODELS, top_n: int = 10,
             n_samples: int = 500, approximate: bool = False, output_dir="results/shap",
             race: str = "ALL", make_plots: bool = True, verbose: bool = True) -> Dict[str, pd.DataFrame]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    importance = {}
    chosen = []

    for model_type in model_types:
        if verbose:
            print(f"\n{'=' * 60}\n{model_type} — outcome={outcome}\n{'=' * 60}")
        rep = find_representative_split(results, model_type, outcome, race)
        if verbose:
            print(f"  Representative split {rep['split_id']}: AUROC={rep['auroc']:.4f} "
                  f"(median={rep['median_auroc']:.4f})")

        fit = retrain_for_split(df, model_type, outcome, rep["random_state"])
        ok, auroc = check_matches_logged_auroc(fit["model"], fit["X_test_scaled"], fit["y_test"],
                                               rep["auroc"])
        if verbose and not ok:
            print(f"  WARNING: rebuilt model has AUROC {auroc:.6f}, bootstrap logged {rep['auroc']:.6f}; "
                  f"the explained model may differ from the evaluated one (changed data, parameters or library versions?)")

        values, X_df = compute_shap_values(model_type, fit["model"], fit["X_train_scaled"],
                                           fit["X_test_scaled"], n_samples=n_samples,
                                           approximate=approximate, verbose=verbose)
        table = importance_table(values, X_df.columns)
        table.to_csv(output_dir / f"shap_importance_{model_type}.csv", index=False)
        importance[model_type] = table
        chosen.append({"model": model_type, "outcome": outcome, "split_id": rep["split_id"],
                       "auroc_logged": rep["auroc"], "auroc_rebuilt": auroc,
                       "matches_logged_auroc": ok})
        if make_plots:
            plot_shap_summary(model_type, values, X_df, output_dir, top_n)
        if verbose:
            print(f"\n  Top {top_n} features:")
            print(table.head(top_n).to_string(index=False))

    pd.DataFrame(chosen).to_csv(output_dir / "representative_splits.csv", index=False)
    comparison = comparison_table(importance, top_n)
    comparison.to_csv(output_dir / "shap_comparison.csv")
    if make_plots:
        plot_comparison(comparison, output_dir / "shap_comparison_all_models.png", top_n)
    return importance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SHAP analysis of the representative models")
    parser.add_argument("--results", required=True,
                        help="bootstrap_100splits_results.csv (used to pick the representative splits)")
    parser.add_argument("--outcome", default="Outcome", help="Outcome column to explain")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--n-samples", type=int, default=500,
                        help="Test rows used for the SHAP computation (0 = all)")
    parser.add_argument("--approximate", action="store_true",
                        help="Use the faster Saabas approximation for tree models (not exact SHAP values)")
    parser.add_argument("--output-dir", default="results/shap")
    args = parser.parse_args()

    run_shap(
        df=pd.read_csv(DATA_FILE, low_memory=False),
        results=pd.read_csv(args.results),
        outcome=args.outcome,
        model_types=args.models,
        top_n=args.top_n,
        n_samples=args.n_samples,
        approximate=args.approximate,
        output_dir=args.output_dir,
    )
