import pandas as pd

from ckd_pipeline.data_utils import filter_by_race


def make_sample_df():
    # 5 patients: White (reference), Black, Other, Other, White
    return pd.DataFrame({
        "RACE_2": [0, 1, 0, 0, 0],  # Black
        "RACE_3": [0, 0, 1, 0, 0],
        "RACE_4": [0, 0, 0, 1, 0],
        "RACE_5": [0, 0, 0, 0, 0],
        "RACE_6": [0, 0, 0, 0, 0],
        "patient_id": [1, 2, 3, 4, 5],
    })


class TestFilterByRace:

    def test_none_returns_everyone(self):
        X = make_sample_df()
        y = pd.Series([0, 1, 0, 1, 0])
        X_out, y_out = filter_by_race(X, y, None)
        assert len(X_out) == 5
        assert len(y_out) == 5

    def test_race_1_selects_reference_group(self):
        # RACE_1 (White) = patients whose RACE_2..6 are all 0 (ids 1 and 5)
        X = make_sample_df()
        y = pd.Series([0, 1, 0, 1, 0])
        X_out, y_out = filter_by_race(X, y, "RACE_1")
        assert sorted(X_out["patient_id"].tolist()) == [1, 5]
        assert len(y_out) == 2

    def test_single_race_column_string(self):
        X = make_sample_df()
        y = pd.Series([0, 1, 0, 1, 0])
        X_out, y_out = filter_by_race(X, y, "RACE_2")
        assert X_out["patient_id"].tolist() == [2]

    def test_list_of_race_columns_any_match(self):
        # Other = any of RACE_3..RACE_6 equals 1
        X = make_sample_df()
        y = pd.Series([0, 1, 0, 1, 0])
        X_out, y_out = filter_by_race(X, y, ["RACE_3", "RACE_4", "RACE_5", "RACE_6"])
        assert sorted(X_out["patient_id"].tolist()) == [3, 4]

    def test_x_and_y_stay_aligned(self):
        # After filtering, the indexes of X and y must line up (both original files had to guarantee this)
        X = make_sample_df()
        y = pd.Series([10, 20, 30, 40, 50])
        X_out, y_out = filter_by_race(X, y, "RACE_2")
        assert y_out.tolist() == [20]
        assert X_out.index.tolist() == y_out.index.tolist()
