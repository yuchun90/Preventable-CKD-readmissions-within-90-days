"""
Data filtering helpers: a single race-filtering interface (LGR style).

The two original scripts each defined a filter with the same meaning but different
argument types:
  - LGR:        filtered_data(X, y, race_columns)        'RACE_1' / 'RACE_2' / list / None
  - RF/KNN/XGB: filtered_test_data(X, y, race_category)  1 / 2 / 'other' / 'All'

That inconsistency was the riskiest spot: if only one side is edited, subgroup
results for different models can silently diverge. Everything now goes through the
LGR-style interface (string / list / None) maintained in this one function.
"""

from typing import Optional, Sequence, Union

import pandas as pd

from .config import ALL_RACE_COLS

RaceSpec = Optional[Union[str, Sequence[str]]]


def filter_by_race(X: pd.DataFrame, y: pd.Series, race_columns: RaceSpec):
    """
    Filter (X, y) to a race subgroup.

    Parameters
    ----------
    race_columns :
        - None                 -> no filtering, return everything (the 'ALL' group)
        - 'RACE_1'             -> White (reference group: RACE_2..6 are all 0)
        - 'RACE_2'             -> rows where that column is 1
        - list, e.g. ['RACE_3','RACE_4','RACE_5','RACE_6'] -> rows where any of the
          columns is 1 (the 'Other' group)
    """
    if race_columns is None:
        return X, y

    if isinstance(race_columns, str):
        race_columns = [race_columns]

    if list(race_columns) == ["RACE_1"]:
        mask = (X[ALL_RACE_COLS].sum(axis=1) == 0)
    else:
        mask = (X[list(race_columns)] == 1).any(axis=1)

    return X[mask], y[mask]
