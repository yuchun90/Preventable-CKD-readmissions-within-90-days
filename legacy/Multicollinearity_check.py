"""
Full multicollinearity diagnostics (revised version).
Includes: correlation matrix, VIF, condition number, and a summary report of
highly collinear features.

Usage:
    python Multicollinearity_check.py --input path/to/x_train.csv [--output-dir results/multicollinearity]

Fixes in this version:
1. bool columns are converted to int so select_dtypes does not drop them
2. if renaming creates duplicate column names, the original name is appended
   (so bars in the bar chart do not overlap)
3. constant columns (variance = 0) are removed and listed first (avoids VIF = NaN)
4. rows with missing values are removed and reported
5. VIF is computed with an intercept term
6. VIF = NaN is flagged separately
7. the bar chart is drawn by numeric position, so number of bars = number of features
8. when some VIF = infinity, the other severe features are still listed
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
warnings.filterwarnings('ignore')


# Figures are saved here; override with --output-dir.
OUTPUT_DIR = Path('results') / 'multicollinearity'

RENAME_MAP = {
        'AGE': 'Age',
        'FEMALE': 'Gender',
        'CKD_stage': 'CKD Stage 1-5',
        'diabetes_TypeI': 'Diabetes Type I',
        'diabetes_TypeII': 'Diabetes Type II',
        'diabetes_BothIII': 'Diabetes Both',
        'diabetes_Other': 'Diabetes Other',
        'isHTN_Heart': 'Hypertensive Heart Disease With Heart Failure',
        'isHTN_Kidney': 'Hypertensive With CKD',
        'isHTN_Cardio': 'Hypertensive Heart Disease and CKD',
        'isHTN_Urg': 'Hypertension Crisis',
        'isLiverDz': 'Liver Disease',
        'isMentalIssue': 'Mental Health Issue',
        'Utils_SID': 'Utilization Inpatient Settings',
        'Utils_SEDD': 'Utilization ED Settings',
        'Utils_SASD': 'Utilization Ambulatory Settings',
        'is_myocardial_infarction': 'Myocardial Infarction',
        'is_congestive_heart_failure': 'Congestive Heart Failure',
        'is_peripheral_vascular_disease': 'Peripheral Vascular Disease',
        'is_cerebrovascular_disease': 'Cerebrovascular Disease',
        'is_dementia': 'Dementia',
        'is_chronic_pulmonary_disease': 'Chronic Pulmonary Disease',
        'is_rheumatic_disease': 'Rheumatic Disease',
        'is_peptic_ulcer_disease': 'Peptic Ulcer Disease',
        'is_mild_liver_disease': 'Mild Liver Disease',
        'is_severe_liver_disease': 'Severe Liver Disease',
        'is_hemiplegia_paraplegia': 'Hemiplegia/Paraplegia',
        'non_metastatic_cancer': 'Non-Metastatic Cancer',
        'is_metastatic_solid_tumor': 'Metastatic Solid Tumor',
        'is_aids_hiv': 'AIDS/HIV',
        'is_renal_disease': 'Renal Disease',
        'diabetes_no_complication': 'Diabetes No Complication',
        'diabetes_with_complication': 'Diabetes With Complication',
        'RACE_2': 'Black',
        'RACE_3': 'Race 3',
        'RACE_4': 'Race 4',
        'RACE_5': 'Race 5',
        'RACE_6': 'Race 6',
        'Medicaid': 'Medicaid',
        'Private_insurance': 'With Private Insurance',
        'Other': 'Other',
        'Miscellaneous': 'Miscellaneous',
        'ZIPINC_QRTL_1': 'ZIP Income Quartile 1',
        'ZIPINC_QRTL_2': 'ZIP Income Quartile 2',
        'ZIPINC_QRTL_3': 'ZIP Income Quartile 3'
    }


# ============================================================
# Step 0: Data preparation
# ============================================================
def _prepare_features(df):
    print("Step 0 | Data preparation")

    # include bool columns and convert them to int
    X = df.select_dtypes(include=[np.number, 'bool']).copy()
    bool_cols = X.select_dtypes(include='bool').columns
    if len(bool_cols) > 0:
        X[bool_cols] = X[bool_cols].astype(int)
        print(f"  bool columns converted to int: {len(bool_cols)}")

    excluded = [c for c in df.columns if c not in X.columns]
    if excluded:
        print(f"  WARNING: non-numeric columns excluded ({len(excluded)}): {excluded}")

    # rename, and check for duplicate column names
    orig_cols = X.columns.tolist()
    new_names = pd.Series([RENAME_MAP.get(c, c) for c in orig_cols])
    dup_mask = new_names.duplicated(keep=False)
    if dup_mask.any():
        print("  WARNING: duplicate names after renaming; original names appended:")
        for orig, new in zip(np.array(orig_cols)[dup_mask], new_names[dup_mask]):
            print(f"     - {orig} → {new}")
        new_names = [
            f"{new} [{orig}]" if dup else new
            for orig, new, dup in zip(orig_cols, new_names, dup_mask)
        ]
    X.columns = list(new_names)

    # missing values
    n_na_rows = X.isna().any(axis=1).sum()
    if n_na_rows > 0:
        na_cols = X.columns[X.isna().any()].tolist()
        print(f"  WARNING: {n_na_rows} rows with missing values removed (columns involved: {na_cols})")
        X = X.dropna()

    # constant columns
    const_cols = X.columns[X.nunique() <= 1].tolist()
    if const_cols:
        print(f"  WARNING: constant columns (variance = 0) removed, VIF undefined: {const_cols}")
        X = X.drop(columns=const_cols)

    if not (bool_cols.size or excluded or dup_mask.any() or n_na_rows or const_cols):
        print("  OK: nothing to fix")
    print()
    return X.astype(float)


def check_multicollinearity(df, vif_threshold=10, corr_threshold=0.8, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 65)
    print("Multicollinearity diagnostic report")
    print("=" * 65)

    X = _prepare_features(df)
    feature_cols = X.columns.tolist()

    print(f"Number of features: {len(feature_cols)}")
    print(f"Number of samples:  {len(X)}\n")

    _check_correlation(X, feature_cols, corr_threshold)
    vif_df = _check_vif(X, feature_cols, vif_threshold)
    _check_condition_number(X)
    _plot_diagnostics(X, feature_cols, vif_df, corr_threshold, output_dir)
    _print_suggestions(vif_df, vif_threshold)

    assert len(vif_df) == len(feature_cols), "Number of VIF results does not match number of features"
    return vif_df


# ============================================================
# Step 1: Correlation matrix
# ============================================================
def _check_correlation(X, feature_cols, threshold):
    print(f"Step 1 | Highly correlated feature pairs (|r| >= {threshold})")

    corr = X.corr()
    high_corr_pairs = []
    for i in range(len(feature_cols)):
        for j in range(i + 1, len(feature_cols)):
            r = corr.iloc[i, j]
            if abs(r) >= threshold:
                high_corr_pairs.append({
                    'Feature A': feature_cols[i],
                    'Feature B': feature_cols[j],
                    'r':         round(r, 4),
                    '|r|':       round(abs(r), 4),
                })

    if high_corr_pairs:
        pair_df = pd.DataFrame(high_corr_pairs).sort_values('|r|', ascending=False)
        print(pair_df.to_string(index=False))
    else:
        print(f"  OK: no highly correlated pairs (threshold {threshold})")
    print()


# ============================================================
# Step 2: VIF (with intercept)
# ============================================================
def _check_vif(X, feature_cols, threshold):
    print(f"Step 2 | VIF (threshold = {threshold}, with intercept)")

    X_const = sm.add_constant(X, has_constant='add')  # column 0 is the constant

    vif_list = []
    for i, col in enumerate(feature_cols):
        try:
            vif_val = variance_inflation_factor(X_const.values, i + 1)
        except Exception:
            vif_val = np.nan

        if np.isnan(vif_val):
            level = 'NaN (cannot be computed)'
        elif np.isinf(vif_val):
            level = 'perfect collinearity'
        elif vif_val < 5:
            level = 'ok'
        elif vif_val < threshold:
            level = 'moderate'
        else:
            level = 'severe'

        vif_list.append({
            'feature': col,
            'VIF':     vif_val if not np.isfinite(vif_val) else round(vif_val, 2),
            'status':  level,
        })

    vif_df = (pd.DataFrame(vif_list)
              .sort_values('VIF', ascending=False, na_position='last')
              .reset_index(drop=True))

    for _, row in vif_df.iterrows():
        print(f"  {row['feature']:<45} VIF={_fmt_vif(row['VIF']):<10} {row['status']}")
    print()
    return vif_df


def _fmt_vif(v):
    if np.isnan(v):
        return 'NaN'
    if np.isinf(v):
        return '∞'
    return f'{v:.2f}'


# ============================================================
# Step 3: Condition number
# ============================================================
def _check_condition_number(X):
    print("Step 3 | Condition number")
    try:
        X_scaled = (X - X.mean()) / X.std()
        cn = np.linalg.cond(X_scaled.values)
        if cn < 30:
            status = 'no problem'
        elif cn < 100:
            status = 'moderate collinearity'
        else:
            status = 'severe collinearity'
        print(f"  Condition number: {cn:.2f} -> {status}")
        print("  (< 30: no problem | 30-100: moderate | > 100: severe)")
    except Exception as e:
        print(f"  Cannot be computed: {e}")
    print()


# ============================================================
# Step 4: Plots
# ============================================================
def _plot_diagnostics(X, feature_cols, vif_df, corr_threshold, output_dir):
    n_features = len(feature_cols)
    annot_size = max(4, min(9, 120 // n_features))

    # Figure 1: correlation heatmap
    fig1, ax1 = plt.subplots(figsize=(14, 12))
    corr = X.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask,
        annot=True, fmt='.2f',
        cmap='coolwarm', center=0, vmin=-1, vmax=1,
        linewidths=0.3, square=True, ax=ax1,
        annot_kws={'size': annot_size},
    )
    ax1.set_title(f'Correlation Matrix (|r| threshold={corr_threshold})',
                  fontsize=12, pad=10)
    ax1.tick_params(axis='x', rotation=45, labelsize=8)
    ax1.tick_params(axis='y', rotation=0, labelsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / 'correlation_matrix.png',
                dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig1)

    # Figure 2: VIF bar chart (numeric positions, so same-named categories are not merged)
    vif_vals = vif_df['VIF'].to_numpy(dtype=float)
    plot_vals = np.where(np.isinf(vif_vals), 100,
                np.where(np.isnan(vif_vals), 0, np.clip(vif_vals, None, 100)))
    colors = [
        '#888888' if np.isnan(v) else
        '#A32D2D' if (np.isinf(v) or v >= 10) else
        '#BA7517' if v >= 5 else
        '#185FA5'
        for v in vif_vals
    ]

    fig2, ax2 = plt.subplots(figsize=(10, max(6, 0.25 * n_features)))
    y = np.arange(len(vif_df))
    bars = ax2.barh(y, plot_vals, color=colors, height=0.6)
    ax2.set_yticks(y)
    ax2.set_yticklabels(vif_df['feature'], fontsize=8)
    ax2.invert_yaxis()  # highest VIF on top
    ax2.axvline(x=5,  color='#BA7517', linestyle='--', linewidth=1.2, label='VIF=5')
    ax2.axvline(x=10, color='#A32D2D', linestyle='--', linewidth=1.2, label='VIF=10')
    ax2.set_xlabel('VIF (capped at 100)')
    ax2.set_title(f'VIF per Feature (n={n_features})', fontsize=12, pad=10)
    ax2.legend(fontsize=9)
    for bar, v in zip(bars, vif_vals):
        ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 _fmt_vif(v), va='center', fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / 'vif_report.png',
                dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig2)

    print(f"Figures saved to {output_dir}: correlation_matrix + vif_report ({len(bars)} bars / {n_features} features)\n")


# ============================================================
# Step 5: Summary of recommendations
# ============================================================
def _print_suggestions(vif_df, vif_threshold):
    print("─" * 65)
    print("Step 5 | Summary of recommendations")
    print("─" * 65)

    v = vif_df['VIF'].astype(float)
    inf_cols = vif_df.loc[np.isinf(v), 'feature'].tolist()
    nan_cols = vif_df.loc[v.isna(), 'feature'].tolist()
    severe   = vif_df[np.isfinite(v) & (v >= vif_threshold)]
    moderate = vif_df[np.isfinite(v) & (v >= 5) & (v < vif_threshold)]

    if inf_cols:
        print("\n  Perfect collinearity (VIF = inf) -> must be fixed:")
        for col in inf_cols:
            print(f"     - {col}")
        print("     Suggestion: drop one of them, or check for a one-hot (sum = 1) problem")

    if nan_cols:
        print("\n  VIF cannot be computed (NaN) -> please check:")
        for col in nan_cols:
            print(f"     - {col}")

    if not severe.empty:
        print(f"\n  Severe collinearity (VIF >= {vif_threshold}) -> needs attention:")
        for _, row in severe.iterrows():
            print(f"     - {row['feature']}（VIF={row['VIF']:.2f}）")
        print("     Suggestion: remove, combine, or use PCA")

    if not moderate.empty:
        print(f"\n  Moderate collinearity (5 <= VIF < {vif_threshold}) -> handle depending on the model:")
        for _, row in moderate.iterrows():
            print(f"     - {row['feature']}（VIF={row['VIF']:.2f}）")
        print("     Suggestion: acceptable for tree-based models; for linear models consider handling it")

    if not (inf_cols or nan_cols or len(severe) or len(moderate)):
        print("\n  All features have VIF < 5; collinearity is minor and modeling can proceed")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multicollinearity diagnostics")
    parser.add_argument("--input", required=True, help="CSV file with the feature matrix")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help="Where to save the figures")
    parser.add_argument("--vif-threshold", type=float, default=10)
    parser.add_argument("--corr-threshold", type=float, default=0.8)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    vif_result = check_multicollinearity(
        df,
        vif_threshold=args.vif_threshold,
        corr_threshold=args.corr_threshold,
        output_dir=args.output_dir,
    )
