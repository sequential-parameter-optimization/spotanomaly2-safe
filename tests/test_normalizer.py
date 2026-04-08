# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Test ScoreNormalizer with various inputs and edge cases."""

import numpy as np
import pytest

from spotanomaly2_safe.scoring.normalizer import ScoreNormalizer
import spotanomaly2_safe.scoring.normalizer as normalizer_module


class TestScoreNormalizer:
    def test_normal_distribution(self):
        rng = np.random.default_rng(42)
        scores = rng.standard_normal(1000)

        normalizer = ScoreNormalizer(normalization_quantile=0.99)
        normalizer.fit(scores)
        result = normalizer.transform(scores)

        assert result.shape == scores.shape
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)

    def test_constant_scores(self):
        scores = np.full(100, 5.0)

        normalizer = ScoreNormalizer()
        normalizer.fit(scores)
        result = normalizer.transform(scores)

        assert result.shape == scores.shape
        np.testing.assert_allclose(result, 0.5)

    def test_single_element(self):
        scores = np.array([3.14])

        normalizer = ScoreNormalizer()
        normalizer.fit(scores)
        result = normalizer.transform(scores)

        assert result.shape == (1,)
        assert 0.0 <= result[0] <= 1.0

    def test_empty_raises(self):
        normalizer = ScoreNormalizer()
        with pytest.raises(ValueError, match="empty"):
            normalizer.fit(np.array([]))

    def test_transform_before_fit_raises(self):
        normalizer = ScoreNormalizer()
        with pytest.raises(ValueError, match="fit before transforming"):
            normalizer.transform(np.array([1.0, 2.0]))

    def test_uniform_scores(self):
        scores = np.linspace(0, 100, 500)

        normalizer = ScoreNormalizer(normalization_quantile=0.95)
        normalizer.fit(scores)
        result = normalizer.transform(scores)

        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)
        # Monotonically increasing input should produce monotonically increasing output
        assert np.all(np.diff(result) >= 0)

    def test_equal_quantiles_fallback(self):
        scores = np.array([1.0, 2.0])
        normalizer = ScoreNormalizer(normalization_quantile=0.5)
        normalizer.fit(scores)
        result = normalizer.transform(scores)
        assert result.shape == (2,)
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)

    def test_different_quantiles(self):
        rng = np.random.default_rng(42)
        scores = rng.standard_normal(1000)

        for q in [0.90, 0.95, 0.99]:
            normalizer = ScoreNormalizer(normalization_quantile=q)
            normalizer.fit(scores)
            result = normalizer.transform(scores)

            assert np.all(result >= 0.0)
            assert np.all(result <= 1.0)

    def test_fit_quantile_order_fallback(self):
        scores = np.array([0.0, 1.0, 2.0, 3.0])

        normalizer = ScoreNormalizer(normalization_quantile=0.0)
        normalizer.fit(scores)

        assert normalizer.is_fitted
        assert normalizer.q_low == 0.0
        assert normalizer.q_high == 3.0

    def test_fit_quantile_order_double_fallback(self, monkeypatch):
        scores = np.array([0.0, 1.0, 2.0, 3.0])

        monkeypatch.setattr(normalizer_module.np, "max", lambda arr: float(np.min(arr)))

        normalizer = ScoreNormalizer(normalization_quantile=0.0)
        normalizer.fit(scores)

        assert normalizer.q_low is not None
        assert normalizer.q_high is not None
        assert normalizer.q_high > normalizer.q_low
