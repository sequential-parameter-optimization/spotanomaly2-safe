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


class TestFilterScorerParamsContract:
    """`_filter_scorer_params` silently drops unknown keys.

    `spotanomaly2` passes a superset of scorer params from YAML, so the
    filter MUST swallow keys it doesn't recognise rather than raise.  This
    is part of the public contract -- changing it would break the wrapper.
    """

    def test_irrelevant_kwarg_silently_dropped(self):
        """An unknown key in scorer_params reaches neither the constructor
        nor the resulting scorer instance."""
        detector = ForecastingAnomalyDetector(
            scorer_name="KMeansScorer",
            scorer_params={
                "n_clusters": 3,
                "irrelevant_kwarg": "junk",
                "max_samples": "auto",  # valid for IF, not KMeans
            },
        )

        # n_clusters survived the filter; the noise did not.
        assert detector.scorer.n_clusters == 3
        assert not hasattr(detector.scorer, "irrelevant_kwarg")
        assert not hasattr(detector.scorer, "max_samples")

    def test_isolation_forest_keeps_max_samples_drops_n_clusters(self):
        """`max_samples` is a valid IF param; `n_clusters` is not."""
        detector = ForecastingAnomalyDetector(
            scorer_name="IsolationForestScorer",
            scorer_params={
                "max_samples": 64,
                "n_clusters": 3,  # silently dropped
                "n_estimators": 20,
                "random_state": 7,
            },
        )
        assert detector.scorer.max_samples == 64
        assert detector.scorer.n_estimators == 20
        assert detector.scorer.random_state == 7
        assert not hasattr(detector.scorer, "n_clusters")

    def test_norm_scorer_keeps_only_ord(self):
        detector = ForecastingAnomalyDetector(
            scorer_name="NormScorer",
            scorer_params={"ord": 3, "n_clusters": 42, "n_estimators": 99},
        )
        assert detector.scorer.ord == 3
        assert not hasattr(detector.scorer, "n_clusters")
        assert not hasattr(detector.scorer, "n_estimators")

    def test_k_alias_is_not_renamed_in_safe(self):
        """The `k` -> `n_clusters` rename lives in the unsafe wrapper.

        If anyone moves that rename into spotanomaly2-safe by accident,
        `scorer_params={"k": 5}` would end up setting n_clusters=5.  This
        test pins the current behaviour: `k` is just an unknown kwarg and
        is silently dropped, leaving n_clusters at its default (3).
        """
        detector = ForecastingAnomalyDetector(
            scorer_name="KMeansScorer",
            scorer_params={"k": 5},
        )

        # n_clusters MUST remain at the constructor default (3), not 5.
        # If this ever flips to 5, someone has duplicated the rename into
        # -safe -- revert and route the alias through the unsafe wrapper.
        assert detector.scorer.n_clusters == 3, (
            "n_clusters became 5 -- somebody added a k->n_clusters rename "
            "into spotanomaly2-safe.  That rename belongs in the unsafe "
            "wrapper, not here."
        )


class TestIsolationForestQuantileBump:
    """The 0.99 -> 0.995 default bump only fires for the magic default."""

    def test_explicit_0_98_is_respected(self):
        det = ForecastingAnomalyDetector(
            scorer_name="IsolationForestScorer", high_quantile=0.98
        )
        assert det.high_quantile == 0.98

    def test_explicit_0_995_is_respected(self):
        det = ForecastingAnomalyDetector(
            scorer_name="IsolationForestScorer", high_quantile=0.995
        )
        assert det.high_quantile == 0.995

    def test_explicit_0_95_is_respected(self):
        det = ForecastingAnomalyDetector(
            scorer_name="IsolationForestScorer", high_quantile=0.95
        )
        assert det.high_quantile == 0.95

    def test_default_0_99_is_bumped(self):
        det = ForecastingAnomalyDetector(scorer_name="IsolationForestScorer")
        assert det.high_quantile == 0.995

    def test_norm_scorer_default_is_not_bumped(self):
        """Bump is IF-specific: NormScorer keeps the default 0.99."""
        det = ForecastingAnomalyDetector(scorer_name="NormScorer")
        assert det.high_quantile == 0.99

    def test_kmeans_default_is_not_bumped(self):
        det = ForecastingAnomalyDetector(scorer_name="KMeansScorer")
        assert det.high_quantile == 0.99


class TestNormalizerRefitOnTest:
    """`score_and_detect` re-fits a fresh ScoreNormalizer on the *test*
    scores rather than reusing the train-fitted one.

    This is a documented (non-obvious) pipeline choice -- preserve it.
    A change here would silently shift the meaning of the normalized
    score column for every downstream consumer.
    """

    def test_normalized_test_scores_reflect_test_distribution(self):
        """Train scores have tiny spread; test scores have huge spread.
        If the normalizer were re-used from training, the test scores
        would all clip to 1.0.  Because it's re-fit on the test, the
        per-row test ranking is preserved within [0, 1].
        """
        rng = np.random.default_rng(0)
        n_train, n_test = 300, 50
        idx_train = pd.RangeIndex(n_train)
        idx_test = pd.RangeIndex(n_train, n_train + n_test)

        # Training: near-perfect fit -> residuals ~ N(0, 0.01).
        true_train = pd.DataFrame(rng.normal(size=(n_train, 1)), index=idx_train)
        pred_train = true_train + rng.normal(scale=0.01, size=(n_train, 1))

        # Test: much wider residuals, monotonically increasing magnitude.
        true_test = pd.DataFrame(np.zeros((n_test, 1)), index=idx_test)
        pred_test = pd.DataFrame(
            np.linspace(0.5, 10.0, n_test).reshape(-1, 1), index=idx_test
        )

        det = ForecastingAnomalyDetector(
            scorer_name="NormScorer", normalize_scores=True
        )
        scores_df, _ = det.fit_score_detect(
            true_train, pred_train, true_test, pred_test
        )

        normalized = scores_df["anomaly_score_normalized"].values

        # If the train-fitted normalizer were applied, every test score
        # would clip to 1.0 (train q_high << test min).  Re-fitting means
        # we see a real spread instead.
        assert normalized.min() < 0.2, (
            "All normalized scores clipped near 1.0 -- looks like the "
            "train-fitted normalizer leaked into test scoring."
        )
        assert normalized.max() > 0.8

        # The normalizer attribute on the detector reflects the train fit
        # (preserved across `score_and_detect` calls), distinct from what
        # was used for transform.
        assert det.normalizer is not None
        assert det.normalizer.q_high is not None
        assert det.normalizer.q_high < 1.0  # train residuals scale ~0.01

    def test_score_and_detect_normalizer_attribute_unchanged(self):
        """Calling score_and_detect must not mutate the train-fitted
        normalizer on the detector instance."""
        true_train, pred_train, true_test, pred_test = _make_synthetic_data()
        det = ForecastingAnomalyDetector(
            scorer_name="NormScorer", normalize_scores=True
        )
        det.fit(true_train, pred_train)

        assert det.normalizer is not None
        q_high_before = det.normalizer.q_high
        q_low_before = det.normalizer.q_low

        # Run scoring on a wildly different test distribution.
        true_test_huge = true_test * 100.0
        det.score_and_detect(true_test_huge, pred_test)

        assert det.normalizer.q_high == q_high_before
        assert det.normalizer.q_low == q_low_before


class TestMinTrainSizeEnforcement:
    """``MIN_TRAIN_SIZE = 100`` is defined in constants.py but the
    pipeline does **not** enforce it.  This is a known audit gap: tiny
    training sets produce statistically meaningless thresholds without
    any warning.  The xfail test below pins the gap so it shows up in CI.
    """

    def test_tiny_train_passes_silently_today(self):
        """Current (non-ideal) behaviour: pipeline accepts n=5 training
        rows without complaint."""
        rng = np.random.default_rng(0)
        y = pd.DataFrame(rng.normal(size=(5, 1)))
        p = pd.DataFrame(rng.normal(size=(5, 1)))

        det = ForecastingAnomalyDetector(
            scorer_name="NormScorer", normalize_scores=False
        )
        det.fit(y, p)  # silent; no exception raised
        assert det.detector.threshold is not None

    @pytest.mark.xfail(
        reason=(
            "MIN_TRAIN_SIZE = 100 is documented in constants.py and "
            "InsufficientDataException is defined in exceptions.py, but "
            "ForecastingAnomalyDetector.fit does not enforce the minimum.  "
            "This xfail pins the audit gap; remove it once fit() grows the "
            "guard `if len(y_true_train) < MIN_TRAIN_SIZE: raise "
            "InsufficientDataException(...)`."
        ),
        strict=True,
    )
    def test_fit_should_raise_below_min_train_size(self):
        from spotanomaly2_safe.constants import MIN_TRAIN_SIZE
        from spotanomaly2_safe.exceptions import InsufficientDataException

        rng = np.random.default_rng(0)
        n = MIN_TRAIN_SIZE - 1  # one below the documented threshold
        y = pd.DataFrame(rng.normal(size=(n, 1)))
        p = pd.DataFrame(rng.normal(size=(n, 1)))

        det = ForecastingAnomalyDetector(
            scorer_name="NormScorer", normalize_scores=False
        )
        with pytest.raises(InsufficientDataException):
            det.fit(y, p)
