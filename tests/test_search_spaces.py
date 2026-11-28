import optuna
import pytest

from ckd_pipeline.models import MODEL_NAMES
from ckd_pipeline.search_spaces import BAYES_SPACE, GRID_SPACE, suggest_params

optuna.logging.set_verbosity(optuna.logging.WARNING)


def test_spaces_cover_exactly_the_known_models():
    assert set(GRID_SPACE) == set(MODEL_NAMES)
    assert set(BAYES_SPACE) == set(MODEL_NAMES)


@pytest.mark.parametrize("model_type", MODEL_NAMES)
def test_suggest_params_respects_space(model_type):
    spec = BAYES_SPACE[model_type]
    seen = []

    def objective(trial):
        params = suggest_params(trial, model_type)
        seen.append(params)
        return 0.0

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(objective, n_trials=15)

    for params in seen:
        assert set(params) == set(spec)
        for name, (kind, a, b, _log) in spec.items():
            if kind == "cat":
                assert params[name] in a
            else:
                assert a <= params[name] <= b
            if kind == "int":
                assert isinstance(params[name], int)


def test_unknown_kind_raises():
    BAYES_SPACE["_tmp"] = {"x": ("weird", 0, 1, False)}
    try:
        study = optuna.create_study()
        with pytest.raises(ValueError):
            study.optimize(lambda t: suggest_params(t, "_tmp"), n_trials=1)
    finally:
        del BAYES_SPACE["_tmp"]
