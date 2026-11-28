import numpy as np
import pytest

from ckd_pipeline.metrics import calculate_additional_metrics, calculate_confidence_interval


class TestCalculateAdditionalMetrics:

    def test_perfect_predictions(self):
        y_true = [0, 0, 1, 1]
        y_pred = [0, 0, 1, 1]
        result = calculate_additional_metrics(y_true, y_pred)
        assert result["fpr"] == 0.0
        assert result["fnr"] == 0.0
        assert result["specificity"] == 1.0
        assert result["tp"] == 2
        assert result["tn"] == 2

    def test_all_false_positive(self):
        y_true = [0, 0, 0, 0]
        y_pred = [1, 1, 1, 1]
        result = calculate_additional_metrics(y_true, y_pred)
        assert result["fpr"] == 1.0
        assert result["specificity"] == 0.0

    def test_known_confusion_matrix(self):
        # tn=3, fp=1, fn=2, tp=4
        y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
        y_pred = [0, 0, 0, 1, 0, 0, 1, 1, 1, 1]
        result = calculate_additional_metrics(y_true, y_pred)
        assert result["tn"] == 3
        assert result["fp"] == 1
        assert result["fn"] == 2
        assert result["tp"] == 4
        assert result["fpr"] == pytest.approx(1 / 4)
        assert result["fnr"] == pytest.approx(2 / 6)
        assert result["specificity"] == pytest.approx(3 / 4)
        # specificity must equal 1 - fpr (the two original files computed it differently; lock in this invariant)
        assert result["specificity"] == pytest.approx(1 - result["fpr"])

    def test_no_negatives_in_ground_truth(self):
        # all ground-truth labels positive: fp+tn=0, so fpr/specificity should be 0, not an error
        y_true = [1, 1, 1]
        y_pred = [1, 1, 0]
        result = calculate_additional_metrics(y_true, y_pred)
        assert result["fpr"] == 0.0
        assert result["specificity"] == 0.0


class TestCalculateConfidenceInterval:

    def test_constant_data_has_zero_std(self):
        data = [5.0] * 10
        result = calculate_confidence_interval(data)
        assert result["mean"] == 5.0
        assert result["std"] == 0.0
        assert result["lower_ci"] == 5.0
        assert result["upper_ci"] == 5.0

    def test_95_percent_ci_bounds(self):
        data = np.arange(1, 101)  # 1..100
        result = calculate_confidence_interval(data, confidence=0.95)
        # 2.5th and 97.5th percentile of 1..100
        assert result["lower_ci"] == pytest.approx(np.percentile(data, 2.5))
        assert result["upper_ci"] == pytest.approx(np.percentile(data, 97.5))

    def test_mean_and_median_match_numpy(self):
        data = [1, 2, 3, 4, 100]
        result = calculate_confidence_interval(data)
        assert result["mean"] == pytest.approx(np.mean(data))
        assert result["median"] == pytest.approx(np.median(data))
