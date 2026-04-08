# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Test QuantileAnomalyDetector fit/detect."""

import numpy as np
import pytest

from spotanomaly2_safe.scoring.detector import QuantileAnomalyDetector


class TestQuantileAnomalyDetector:
    def test_fit_detect_basic(self):
        rng = np.random.default_rng(42)
        train_scores = rng.standard_normal(1000)
        test_scores = rng.standard_normal(200)

        detector = QuantileAnomalyDetector(high_quantile=0.95)
        detector.fit(train_scores)
        flags = detector.detect(test_scores)

        assert flags.shape == (200,)
        assert set(np.unique(flags)).issubset({0, 1})

    def test_threshold_computed_correctly(self):
        scores = np.arange(100, dtype=float)

        detector = QuantileAnomalyDetector(high_quantile=0.90)
        detector.fit(scores)

        expected_threshold = np.quantile(scores, 0.90)
        assert detector.threshold == pytest.approx(expected_threshold)

    def test_high_scores_flagged(self):
        train_scores = np.arange(100, dtype=float)
        test_scores = np.array([50.0, 99.0, 100.0, 200.0])

        detector = QuantileAnomalyDetector(high_quantile=0.95)
        detector.fit(train_scores)
        flags = detector.detect(test_scores)

        # 200 and 100 should be above the 95th percentile threshold
        assert flags[-1] == 1
        assert flags[-2] == 1

    def test_detect_before_fit_raises(self):
        detector = QuantileAnomalyDetector()
        with pytest.raises(ValueError, match="fit before detecting"):
            detector.detect(np.array([1.0, 2.0]))

    def test_all_normal_no_flags(self):
        train_scores = np.ones(100)
        test_scores = np.ones(50)

        detector = QuantileAnomalyDetector(high_quantile=0.99)
        detector.fit(train_scores)
        flags = detector.detect(test_scores)

        assert np.all(flags == 0)

    def test_all_nan_raises(self):
        detector = QuantileAnomalyDetector()
        with pytest.raises(ValueError, match="all training scores are NaN"):
            detector.fit(np.array([np.nan, np.nan, np.nan]))

    def test_output_is_integer(self):
        rng = np.random.default_rng(42)
        scores = rng.standard_normal(500)

        detector = QuantileAnomalyDetector(high_quantile=0.99)
        detector.fit(scores)
        flags = detector.detect(scores)

        assert flags.dtype == int

    def test_fit_all_nan_raises(self):
        detector = QuantileAnomalyDetector(high_quantile=0.95)
        with pytest.raises(ValueError, match="all training scores are NaN"):
            detector.fit(np.array([np.nan, np.nan]))
