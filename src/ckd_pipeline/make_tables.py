"""
Turn the bootstrap confidence-interval file into paper-ready tables.

Usage:
    python -m ckd_pipeline.make_tables --input results/<date>/bootstrap_100splits_confidence_intervals.csv
        [--metrics auroc auprc recall_optimal ...] [--digits 3] [--output-dir results/<date>/tables]

For every metric one table is written (tables/<metric>.csv):
    rows    = outcome x model
    columns = race group (White, African American, Other, ALL)
    cells   = "mean (lower-upper)", the 95% percentile CI over the bootstrap splits
plus tables/all_metrics.csv, which stacks all of them (one extra column: metric).
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

from .config import MODEL_TYPES, RACE_GROUPS

# Metrics reported by default: threshold-free metrics plus the optimal-threshold ones.
DEFAULT_METRICS = [
    "auroc", "auprc",
    "precision_optimal", "recall_optimal", "specificity_optimal",
    "f1_score_optimal", "f2_score_optimal",
]

RACE_ORDER = [name for _, name in RACE_GROUPS]


def format_cell(mean: float, lower: float, upper: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} ({lower:.{digits}f}–{upper:.{digits}f})"


def _ordered(values: Sequence[str], preferred: Sequence[str]) -> List[str]:
    """Values in the preferred order first, then any others in order of appearance."""
    present = list(dict.fromkeys(values))
    return [v for v in preferred if v in present] + [v for v in present if v not in preferred]


def build_metric_table(ci: pd.DataFrame, metric: str, digits: int = 3) -> pd.DataFrame:
    """One table for one metric: rows (outcome, model), columns race, cells 'mean (lo-hi)'."""
    sub = ci[ci["metric"] == metric].copy()
    if sub.empty:
        raise ValueError(f"Metric '{metric}' not found in the confidence-interval file")

    sub["cell"] = [format_cell(m, lo, hi, digits)
                   for m, lo, hi in zip(sub["mean"], sub["lower_ci"], sub["upper_ci"])]
    wide = sub.pivot(index=["outcome", "model"], columns="race", values="cell")

    outcomes = list(dict.fromkeys(sub["outcome"]))                 # order of appearance
    models = _ordered(sub["model"], MODEL_TYPES)
    races = _ordered(sub["race"], RACE_ORDER)
    row_order = [(o, m) for o in outcomes for m in models if (o, m) in wide.index]
    return wide.loc[row_order, races]


def build_all_tables(ci: pd.DataFrame, metrics: Sequence[str] = DEFAULT_METRICS,
                     digits: int = 3) -> Dict[str, pd.DataFrame]:
    tables = {}
    for metric in metrics:
        if metric not in set(ci["metric"]):
            print(f"  Skipping '{metric}': not in the file")
            continue
        tables[metric] = build_metric_table(ci, metric, digits)
    return tables


def main(input_path, metrics: Optional[Sequence[str]] = None, digits: int = 3,
         output_dir=None) -> Dict[str, pd.DataFrame]:
    input_path = Path(input_path)
    output_dir = Path(output_dir) if output_dir else input_path.parent / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    ci = pd.read_csv(input_path)
    tables = build_all_tables(ci, metrics or DEFAULT_METRICS, digits)
    if not tables:
        raise ValueError("None of the requested metrics were found in the file")

    stacked = []
    for metric, table in tables.items():
        table.to_csv(output_dir / f"{metric}.csv")
        stacked.append(table.reset_index().assign(metric=metric))
    pd.concat(stacked, ignore_index=True).to_csv(output_dir / "all_metrics.csv", index=False)

    print(f"Wrote {len(tables)} tables + all_metrics.csv to {output_dir}")
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Make paper-ready tables from bootstrap CIs")
    parser.add_argument("--input", required=True,
                        help="bootstrap_100splits_confidence_intervals.csv")
    parser.add_argument("--metrics", nargs="+", default=None,
                        help=f"Metrics to tabulate; default: {' '.join(DEFAULT_METRICS)}")
    parser.add_argument("--digits", type=int, default=3)
    parser.add_argument("--output-dir", default=None,
                        help="Default: a 'tables' folder next to the input file")
    args = parser.parse_args()
    main(args.input, metrics=args.metrics, digits=args.digits, output_dir=args.output_dir)
