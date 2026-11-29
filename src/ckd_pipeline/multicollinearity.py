"""
Multicollinearity diagnostics: correlation pairs, VIF, condition number, figures.

Ported from the legacy Multicollinearity_check.py. The logic is the same, but:
  - every step is a function that RETURNS data (DataFrames), instead of only printing
  - VIF is computed with numpy (regress each feature on all the others plus an intercept,
    VIF = 1 / (1 - R^2)), so statsmodels is no longer needed; the numbers match
    statsmodels' variance_inflation_factor on a design matrix with a constant
  - nothing is hard-coded: input and output paths are arguments

Usage:
    python -m ckd_pipeline.multicollinearity --input path/to/x_train.csv [--output-dir results/multicollinearity]

Preparation rules (same as the legacy script):
  1. bool columns are converted to int
  2. non-numeric columns are excluded and reported
  3. columns are renamed with RENAME_MAP; if renaming creates duplicates, the original
     name is appended, e.g. "Other [Other]"
  4. rows with missing values are dropped and reported
  5. constant columns (variance = 0) are dropped and reported (their VIF is undefined)
"""

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .feature_names import FEATURE_DISPLAY_NAMES

# Kept under its old name for backward compatibility.
RENAME_MAP = FEATURE_DISPLAY_NAMES

# Perfect collinearity: R^2 this close to 1 is treated as exactly 1 (VIF = infinity).
_R2_ONE_TOL = 1e-10


# ---------------------------------------------------------------------------
# Step 0: preparation
# ---------------------------------------------------------------------------
def prepare_features(df: pd.DataFrame, rename: bool = True) -> Tuple[pd.DataFrame, Dict]:
    """Clean a feature table for the diagnostics. Returns (X as float, report dict)."""
    report = {"bool_cols": [], "excluded_cols": [], "duplicate_names": [],
              "n_rows_dropped_na": 0, "na_cols": [], "constant_cols": []}

    X = df.select_dtypes(include=[np.number, 'bool']).copy()
    bool_cols = X.select_dtypes(include='bool').columns.tolist()
    if bool_cols:
        X[bool_cols] = X[bool_cols].astype(int)
        report["bool_cols"] = bool_cols

    report["excluded_cols"] = [c for c in df.columns if c not in X.columns]

    if rename:
        orig_cols = X.columns.tolist()
        new_names = pd.Series([RENAME_MAP.get(c, c) for c in orig_cols])
        dup_mask = new_names.duplicated(keep=False).to_numpy()
        if dup_mask.any():
            report["duplicate_names"] = [
                (o, n) for o, n, d in zip(orig_cols, new_names, dup_mask) if d
            ]
            new_names = [f"{n} [{o}]" if d else n
                         for o, n, d in zip(orig_cols, new_names, dup_mask)]
        X.columns = list(new_names)

    n_na_rows = int(X.isna().any(axis=1).sum())
    if n_na_rows > 0:
        report["na_cols"] = X.columns[X.isna().any()].tolist()
        report["n_rows_dropped_na"] = n_na_rows
        X = X.dropna()

    const_cols = X.columns[X.nunique() <= 1].tolist()
    if const_cols:
        report["constant_cols"] = const_cols
        X = X.drop(columns=const_cols)

    return X.astype(float), report


# ---------------------------------------------------------------------------
# Step 1: correlation
# ---------------------------------------------------------------------------
def correlation_pairs(X: pd.DataFrame, threshold: float = 0.8) -> pd.DataFrame:
    """Feature pairs with |r| >= threshold, sorted by |r| (descending)."""
    corr = X.corr()
    cols = corr.columns.tolist()
    rows = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if abs(r) >= threshold:
                rows.append({"feature_a": cols[i], "feature_b": cols[j],
                             "r": round(r, 4), "abs_r": round(abs(r), 4)})
    out = pd.DataFrame(rows, columns=["feature_a", "feature_b", "r", "abs_r"])
    return out.sort_values("abs_r", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 2: VIF (with intercept)
# ---------------------------------------------------------------------------
def _vif_status(v: float, threshold: float) -> str:
    if np.isnan(v):
        return "NaN (cannot be computed)"
    if np.isinf(v):
        return "perfect collinearity"
    if v < 5:
        return "ok"
    if v < threshold:
        return "moderate"
    return "severe"


def compute_vif(X: pd.DataFrame, threshold: float = 10) -> pd.DataFrame:
    """
    VIF of every column: regress it on all other columns plus an intercept,
    VIF = 1 / (1 - R^2). Returns columns feature, VIF, status, sorted by VIF descending
    (NaN last).
    """
    A_all = X.to_numpy(dtype=float)
    n, p = A_all.shape
    ones = np.ones((n, 1))
    vifs = []
    for i in range(p):
        y = A_all[:, i]
        A = np.hstack([np.delete(A_all, i, axis=1), ones])
        try:
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            resid = y - A @ coef
            ss_res = float(resid @ resid)
            ss_tot = float(((y - y.mean()) ** 2).sum())
            if ss_tot == 0:
                vifs.append(np.nan)
                continue
            r2 = 1.0 - ss_res / ss_tot
            vifs.append(np.inf if r2 >= 1.0 - _R2_ONE_TOL else 1.0 / (1.0 - r2))
        except np.linalg.LinAlgError:
            vifs.append(np.nan)

    out = pd.DataFrame({"feature": X.columns, "VIF": vifs})
    out["status"] = [_vif_status(v, threshold) for v in out["VIF"]]
    return out.sort_values("VIF", ascending=False, na_position="last").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 3: condition number
# ---------------------------------------------------------------------------
def condition_number(X: pd.DataFrame) -> Tuple[float, str]:
    """Condition number of the standardized feature matrix, with a verbal status."""
    X_scaled = (X - X.mean()) / X.std()
    cn = float(np.linalg.cond(X_scaled.to_numpy()))
    if cn < 30:
        status = "no problem"
    elif cn < 100:
        status = "moderate collinearity"
    else:
        status = "severe collinearity"
    return cn, status


# ---------------------------------------------------------------------------
# Step 4: figures (needs matplotlib and seaborn)
# ---------------------------------------------------------------------------
def fmt_vif(v: float) -> str:
    if np.isnan(v):
        return "NaN"
    if np.isinf(v):
        return "inf"
    return f"{v:.2f}"


def plot_diagnostics(X: pd.DataFrame, vif_df: pd.DataFrame, output_dir,
                     corr_threshold: float = 0.8) -> Tuple[Path, Path]:
    """Save the correlation heatmap and the VIF bar chart; return their paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    n_features = X.shape[1]
    annot_size = max(4, min(9, 120 // max(n_features, 1)))

    # Figure 1: correlation heatmap
    fig1, ax1 = plt.subplots(figsize=(14, 12))
    corr = X.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                vmin=-1, vmax=1, linewidths=0.3, square=True, ax=ax1,
                annot_kws={"size": annot_size})
    ax1.set_title(f"Correlation Matrix (|r| threshold={corr_threshold})", fontsize=12, pad=10)
    ax1.tick_params(axis="x", rotation=45, labelsize=8)
    ax1.tick_params(axis="y", rotation=0, labelsize=8)
    plt.tight_layout()
    corr_path = output_dir / "correlation_matrix.png"
    fig1.savefig(corr_path, dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # Figure 2: VIF bar chart (drawn by numeric position so same-named features do not merge)
    vif_vals = vif_df["VIF"].to_numpy(dtype=float)
    plot_vals = np.where(np.isinf(vif_vals), 100,
                         np.where(np.isnan(vif_vals), 0, np.clip(vif_vals, None, 100)))
    colors = [
        "#888888" if np.isnan(v) else
        "#A32D2D" if (np.isinf(v) or v >= 10) else
        "#BA7517" if v >= 5 else
        "#185FA5"
        for v in vif_vals
    ]
    fig2, ax2 = plt.subplots(figsize=(10, max(6, 0.25 * n_features)))
    y = np.arange(len(vif_df))
    bars = ax2.barh(y, plot_vals, color=colors, height=0.6)
    ax2.set_yticks(y)
    ax2.set_yticklabels(vif_df["feature"], fontsize=8)
    ax2.invert_yaxis()  # highest VIF on top
    ax2.axvline(x=5, color="#BA7517", linestyle="--", linewidth=1.2, label="VIF=5")
    ax2.axvline(x=10, color="#A32D2D", linestyle="--", linewidth=1.2, label="VIF=10")
    ax2.set_xlabel("VIF (capped at 100)")
    ax2.set_title(f"VIF per Feature (n={n_features})", fontsize=12, pad=10)
    ax2.legend(fontsize=9)
    for bar, v in zip(bars, vif_vals):
        ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 fmt_vif(v), va="center", fontsize=8)
    plt.tight_layout()
    vif_path = output_dir / "vif_report.png"
    fig2.savefig(vif_path, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    return corr_path, vif_path


# ---------------------------------------------------------------------------
# Step 5: text summary
# ---------------------------------------------------------------------------
def summary_text(vif_df: pd.DataFrame, vif_threshold: float = 10) -> str:
    v = vif_df["VIF"].astype(float)
    inf_cols = vif_df.loc[np.isinf(v), "feature"].tolist()
    nan_cols = vif_df.loc[v.isna(), "feature"].tolist()
    severe = vif_df[np.isfinite(v) & (v >= vif_threshold)]
    moderate = vif_df[np.isfinite(v) & (v >= 5) & (v < vif_threshold)]

    lines = []
    if inf_cols:
        lines.append("Perfect collinearity (VIF = inf) -> must be fixed:")
        lines += [f"  - {c}" for c in inf_cols]
        lines.append("  Suggestion: drop one of them, or check for a one-hot (sum = 1) problem")
    if nan_cols:
        lines.append("VIF cannot be computed (NaN) -> please check:")
        lines += [f"  - {c}" for c in nan_cols]
    if not severe.empty:
        lines.append(f"Severe collinearity (VIF >= {vif_threshold}) -> needs attention:")
        lines += [f"  - {r.feature} (VIF={r.VIF:.2f})" for r in severe.itertuples()]
        lines.append("  Suggestion: remove, combine, or use PCA")
    if not moderate.empty:
        lines.append(f"Moderate collinearity (5 <= VIF < {vif_threshold}) -> handle depending on the model:")
        lines += [f"  - {r.feature} (VIF={r.VIF:.2f})" for r in moderate.itertuples()]
        lines.append("  Suggestion: acceptable for tree-based models; for linear models consider handling it")
    if not lines:
        lines.append("All features have VIF < 5; collinearity is minor and modeling can proceed")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def check_multicollinearity(df: pd.DataFrame, vif_threshold: float = 10,
                            corr_threshold: float = 0.8, output_dir=None,
                            plots: bool = True, verbose: bool = True) -> Dict:
    """
    Run all diagnostics. If output_dir is given, vif.csv, high_corr_pairs.csv and (if
    plots=True) the two figures are saved there.

    Returns a dict with keys: X, report, corr_pairs, vif, condition_number, condition_status.
    """
    X, report = prepare_features(df)
    pairs = correlation_pairs(X, corr_threshold)
    vif_df = compute_vif(X, vif_threshold)
    cn, cn_status = condition_number(X)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        vif_df.to_csv(output_dir / "vif.csv", index=False)
        pairs.to_csv(output_dir / "high_corr_pairs.csv", index=False)
        if plots:
            plot_diagnostics(X, vif_df, output_dir, corr_threshold)

    if verbose:
        print("=" * 65)
        print("Multicollinearity diagnostic report")
        print("=" * 65)
        print(f"Features: {X.shape[1]}   Samples: {len(X)}\n")
        for key, label in [("excluded_cols", "non-numeric columns excluded"),
                           ("constant_cols", "constant columns removed"),
                           ("na_cols", "columns with missing values")]:
            if report[key]:
                print(f"  WARNING {label}: {report[key]}")
        if report["n_rows_dropped_na"]:
            print(f"  WARNING {report['n_rows_dropped_na']} rows with missing values dropped")
        if report["duplicate_names"]:
            print(f"  WARNING duplicate names after renaming (original name appended): "
                  f"{report['duplicate_names']}")
        print(f"\nHighly correlated pairs (|r| >= {corr_threshold}):")
        print(pairs.to_string(index=False) if len(pairs) else "  none")
        print(f"\nVIF (threshold = {vif_threshold}, with intercept):")
        for r in vif_df.itertuples():
            print(f"  {r.feature:<45} VIF={fmt_vif(r.VIF):<10} {r.status}")
        print(f"\nCondition number: {cn:.2f} -> {cn_status}")
        print("  (< 30: no problem | 30-100: moderate | > 100: severe)\n")
        print(summary_text(vif_df, vif_threshold))

    return {"X": X, "report": report, "corr_pairs": pairs, "vif": vif_df,
            "condition_number": cn, "condition_status": cn_status}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multicollinearity diagnostics")
    parser.add_argument("--input", required=True, help="CSV file with the feature matrix")
    parser.add_argument("--output-dir", default="results/multicollinearity",
                        help="Where to save vif.csv, high_corr_pairs.csv and the figures")
    parser.add_argument("--vif-threshold", type=float, default=10)
    parser.add_argument("--corr-threshold", type=float, default=0.8)
    parser.add_argument("--no-plots", action="store_true", help="Skip the figures")
    args = parser.parse_args()

    check_multicollinearity(
        pd.read_csv(args.input),
        vif_threshold=args.vif_threshold,
        corr_threshold=args.corr_threshold,
        output_dir=args.output_dir,
        plots=not args.no_plots,
    )
