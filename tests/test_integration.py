# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""End-to-end integration tests for ForecastingAnomalyDetector."""

import numpy as np
import pandas as pd
import pytest

from spotanomaly2_safe.scoring.pipeline import ForecastingAnomalyDetector


def _make_synthetic_data(n_train=300, n_test=100, n_cols=3, seed=42):
    """Generate synthetic train/test DataFrames for anomaly detection."""
    rng = np.random.default_rng(seed)
    idx_train = pd.date_range("2025-01-01", periods=n_train, freq="5min")
    idx_test = pd.date_range(
        idx_train[-1] + pd.Timedelta("5min"), periods=n_test, freq="5min"
    )
    cols = [f"sensor_{i}" for i in range(n_cols)]

    true_train = pd.DataFrame(
        rng.standard_normal((n_train, n_cols)), index=idx_train, columns=cols
    )
    pred_train = true_train + rng.normal(0, 0.1, (n_train, n_cols))

    true_test = pd.DataFrame(
        rng.standard_normal((n_test, n_cols)), index=idx_test, columns=cols
    )
    pred_test = true_test + rng.normal(0, 0.1, (n_test, n_cols))

    return true_train, pred_train, true_test, pred_test


class TestForecastingAnomalyDetectorIntegration:
    @pytest.mark.parametrize(
        "scorer_name",
        ["KMeansScorer", "NormScorer", "IsolationForestScorer"],
    )
    def test_fit_score_detect_all_scorers(self, scorer_name):
        true_train, pred_train, true_test, pred_test = _make_synthetic_data()

        detector = ForecastingAnomalyDetector(
            scorer_name=scorer_name,
            scorer_params={"n_clusters": 3},
            high_quantile=0.95,
            normalize_scores=True,
            normalization_quantile=0.99,
        )
        scores_df, flags_df = detector.fit_score_detect(
            y_true_train=true_train,
            y_pred_train=pred_train,
            y_true_test=true_test,
            y_pred_test=pred_test,
        )

        # Correct columns
        assert list(scores_df.columns) == ["anomaly_score", "anomaly_score_normalized"]
        assert list(flags_df.columns) == ["anomaly_flag"]

        # Index matches test input
        pd.testing.assert_index_equal(scores_df.index, true_test.index)
        pd.testing.assert_index_equal(flags_df.index, true_test.index)

        # Value ranges
        assert np.all(scores_df["anomaly_score_normalized"].values >= 0.0)
        assert np.all(scores_df["anomaly_score_normalized"].values <= 1.0)
        assert set(flags_df["anomaly_flag"].unique()).issubset({0, 1})

    def test_without_normalization(self):
        true_train, pred_train, true_test, pred_test = _make_synthetic_data()

        detector = ForecastingAnomalyDetector(
            scorer_name="NormScorer",
            normalize_scores=False,
        )
        scores_df, flags_df = detector.fit_score_detect(
            y_true_train=true_train,
            y_pred_train=pred_train,
            y_true_test=true_test,
            y_pred_test=pred_test,
        )

        assert list(scores_df.columns) == ["anomaly_score"]
        assert "anomaly_score_normalized" not in scores_df.columns
        assert list(flags_df.columns) == ["anomaly_flag"]

    def test_single_column_data(self):
        true_train, pred_train, true_test, pred_test = _make_synthetic_data(n_cols=1)

        detector = ForecastingAnomalyDetector(scorer_name="KMeansScorer")
        scores_df, flags_df = detector.fit_score_detect(
            y_true_train=true_train,
            y_pred_train=pred_train,
            y_true_test=true_test,
            y_pred_test=pred_test,
        )

        assert scores_df.shape[0] == 100
        assert flags_df.shape[0] == 100

    def test_unknown_scorer_raises(self):
        with pytest.raises(ValueError, match="Unknown scorer"):
            ForecastingAnomalyDetector(scorer_name="BogusScorer")

    def test_separate_fit_and_score_detect(self):
        true_train, pred_train, true_test, pred_test = _make_synthetic_data()

        detector = ForecastingAnomalyDetector(scorer_name="NormScorer")
        detector.fit(true_train, pred_train)
        scores_df, flags_df = detector.score_and_detect(true_test, pred_test)

        assert scores_df.shape[0] == 100
        assert flags_df.shape[0] == 100

    def test_isolation_forest_default_quantile(self):
        true_train, pred_train, true_test, pred_test = _make_synthetic_data()

        detector = ForecastingAnomalyDetector(
            scorer_name="IsolationForestScorer",
            normalize_scores=False,
        )
        scores_df, flags_df = detector.fit_score_detect(
            y_true_train=true_train,
            y_pred_train=pred_train,
            y_true_test=true_test,
            y_pred_test=pred_test,
        )

        assert detector.high_quantile == 0.995
        assert scores_df.shape[0] == 100

    def test_anomalous_data_gets_flagged(self):
        """Inject obvious anomalies and verify they get flagged."""
        rng = np.random.default_rng(42)
        n_train, n_test = 500, 100
        idx_train = pd.date_range("2025-01-01", periods=n_train, freq="5min")
        idx_test = pd.date_range(
            idx_train[-1] + pd.Timedelta("5min"), periods=n_test, freq="5min"
        )

        true_train = pd.DataFrame(
            rng.standard_normal((n_train, 1)), index=idx_train, columns=["v"]
        )
        pred_train = true_train + rng.normal(0, 0.05, (n_train, 1))

        true_test = pd.DataFrame(
            rng.standard_normal((n_test, 1)), index=idx_test, columns=["v"]
        )
        pred_test = true_test.copy()
        # Inject large residuals at last 5 points
        pred_test.iloc[-5:] = pred_test.iloc[-5:] + 50.0

        detector = ForecastingAnomalyDetector(
            scorer_name="NormScorer",
            high_quantile=0.90,
            normalize_scores=True,
        )
        scores_df, flags_df = detector.fit_score_detect(
            y_true_train=true_train,
            y_pred_train=pred_train,
            y_true_test=true_test,
            y_pred_test=pred_test,
        )

        # The last 5 points should have high scores
        assert flags_df["anomaly_flag"].iloc[-5:].sum() >= 4

    def test_isolation_forest_default_quantile_is_adjusted(self):
        detector = ForecastingAnomalyDetector(
            scorer_name="IsolationForestScorer",
            high_quantile=0.99,
        )

        assert detector.high_quantile == 0.995
