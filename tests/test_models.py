import json

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

from ckd_pipeline.models import (
    FIXED_PARAMS, MODEL_NAMES, build_base, build_final, get_model, load_best_params,
)


class TestBuild:

    def test_build_base_returns_right_classes(self):
        assert isinstance(build_base("LogisticRegression", 0), LogisticRegression)
        assert isinstance(build_base("KNN", 0), KNeighborsClassifier)
        assert isinstance(build_base("RF", 0), RandomForestClassifier)
        assert isinstance(build_base("XGBoost", 0), XGBClassifier)

    def test_seed_goes_to_random_state_except_knn(self):
        assert build_base("RF", 7).get_params()["random_state"] == 7
        assert build_base("LogisticRegression", 7).get_params()["random_state"] == 7
        assert build_base("XGBoost", 7).get_params()["random_state"] == 7
        assert "random_state" not in build_base("KNN", 7).get_params()

    def test_build_final_merges_fixed_and_tuned_params(self):
        model = build_final("LogisticRegression", 3, {"C": 5.0, "penalty": "l1"})
        p = model.get_params()
        assert p["C"] == 5.0 and p["penalty"] == "l1"
        # fixed parameters are present too: tuning and evaluation see the same settings
        assert p["solver"] == "liblinear"
        assert p["class_weight"] == "balanced"
        assert p["max_iter"] == 1000
        assert p["random_state"] == 3

    def test_unknown_model_raises(self):
        for fn in (lambda: build_base("SVM", 0), lambda: build_final("SVM", 0, {}),
                   lambda: get_model("SVM"), lambda: load_best_params("SVM")):
            with pytest.raises(ValueError):
                fn()


class TestLoadBestParams:

    def _write(self, path, params):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(params))

    def test_outcome_specific_takes_precedence(self, tmp_path):
        self._write(tmp_path / "RF.json", {"n_estimators": 111})
        self._write(tmp_path / "Outcome_ED" / "RF.json", {"n_estimators": 222})
        assert load_best_params("RF", tuning_dir=tmp_path, outcome="Outcome_ED") == {"n_estimators": 222}

    def test_falls_back_to_generic_json(self, tmp_path):
        self._write(tmp_path / "RF.json", {"n_estimators": 111})
        assert load_best_params("RF", tuning_dir=tmp_path, outcome="Outcome_6m") == {"n_estimators": 111}

    def test_falls_back_to_builtin_when_no_files(self, tmp_path):
        params = load_best_params("RF", tuning_dir=tmp_path, outcome="Outcome_SID")
        assert params["n_estimators"] == 305

    def test_fallback_is_a_copy(self, tmp_path):
        a = load_best_params("KNN", tuning_dir=tmp_path)
        a["n_neighbors"] = -1
        assert load_best_params("KNN", tuning_dir=tmp_path)["n_neighbors"] == 50


class TestGetModel:

    def test_default_random_state_is_42_and_fixed_params_applied(self):
        model = get_model("LogisticRegression", params={"C": 0.1, "penalty": "l1"})
        p = model.get_params()
        assert p["random_state"] == 42
        assert p["class_weight"] == "balanced"
        assert p["solver"] == "liblinear"

    def test_params_random_state_overrides_default(self):
        model = get_model("RF", params={"n_estimators": 10, "random_state": 5})
        assert model.get_params()["random_state"] == 5

    def test_explicit_params_skip_json_lookup(self):
        model = get_model("KNN", params={"n_neighbors": 7})
        assert model.get_params()["n_neighbors"] == 7

    def test_all_model_names_buildable(self):
        for name in MODEL_NAMES:
            assert name in FIXED_PARAMS
            assert get_model(name) is not None
