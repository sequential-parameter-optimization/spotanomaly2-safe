# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Test each anomaly scorer with synthetic residual data."""

import builtins

import numpy as np
import pytest

from spotanomaly2_safe.scoring._vendors import (
    IsolationForest,
    StandardScaler,
    _average_path_length,
    _build_tree,
)
from spotanomaly2_safe.scoring.scorers import (
    IsolationForestAnomalyScorer,
    KMeansAnomalyScorer,
    NormAnomalyScorer,
)


@pytest.fixture
def residuals_1d():
    rng = np.random.default_rng(42)
    return rng.standard_normal(200)


@pytest.fixture
def residuals_2d():
    rng = np.random.default_rng(42)
    return rng.standard_normal((200, 3))


class TestKMeansAnomalyScorer:
    def test_fit_score_1d(self, residuals_1d):
        scorer = KMeansAnomalyScorer(n_clusters=3)
        scorer.fit(residuals_1d)
        scores = scorer.score(residuals_1d)

        assert scores.shape == (200,)
        assert scores.dtype == np.float64
        assert np.all(scores >= 0)

    def test_fit_score_2d(self, residuals_2d):
        scorer = KMeansAnomalyScorer(n_clusters=3)
        scorer.fit(residuals_2d)
        scores = scorer.score(residuals_2d)

        assert scores.shape == (200,)
        assert scores.dtype == np.float64
        assert np.all(scores >= 0)

    def test_auto_select_k(self, residuals_2d):
        scorer = KMeansAnomalyScorer(auto_select_k=True, k_min=2, k_max=6)
        scorer.fit(residuals_2d)

        assert scorer.elbow_results is not None
        assert scorer.n_clusters >= 2
        assert scorer.n_clusters <= 6

        scores = scorer.score(residuals_2d)
        assert scores.shape == (200,)

    def test_score_before_fit_raises(self, residuals_1d):
        scorer = KMeansAnomalyScorer()
        with pytest.raises(ValueError, match="fit before scoring"):
            scorer.score(residuals_1d)

    def test_compute_elbow_point_small_k_values(self):
        scorer = KMeansAnomalyScorer(n_clusters=7)
        assert scorer._compute_elbow_point([], []) == 7
        assert scorer._compute_elbow_point([2, 3], [10.0, 9.0]) == 3

    def test_compute_elbow_point_handles_non_positive_inertia(self):
        scorer = KMeansAnomalyScorer(k_min=1, k_max=5)
        k_values = [1, 2, 3]
        inertias = [0.0, 0.0, 0.0]

        optimal_k = scorer._compute_elbow_point(k_values, inertias)
        assert 1 <= optimal_k <= 5

    def test_compute_elbow_point_empty_decreases(self):
        scorer = KMeansAnomalyScorer()
        k_values = [1, 2, 3]
        inertias = [1.0]

        assert scorer._compute_elbow_point(k_values, inertias) == 1

    def test_compute_elbow_point_single_decrease_path(self):
        scorer = KMeansAnomalyScorer(k_min=1, k_max=10)
        k_values = [2, 3, 4]
        inertias = [100.0, 90.0]

        optimal_k = scorer._compute_elbow_point(k_values, inertias)
        assert optimal_k in k_values

    def test_find_elbow_threshold_paths(self):
        scorer = KMeansAnomalyScorer(n_clusters=6)

        assert scorer._find_elbow_threshold([], []) == 6
        assert scorer._find_elbow_threshold([2, 3, 4], []) == 2
        assert scorer._find_elbow_threshold([2, 3, 4], [50.0, 2.0]) == 4
        assert scorer._find_elbow_threshold([2, 3, 4], [50.0, 40.0]) == 3

    def test_compute_elbow_point_second_derivatives_empty_fallback(self, monkeypatch):
        scorer = KMeansAnomalyScorer()

        original_range = builtins.range

        def patched_range(*args):
            if args == (1, 2):
                return []
            return original_range(*args)

        monkeypatch.setattr(builtins, "range", patched_range)

        # decreases has length 2, but patched range empties second_derivatives loop,
        # forcing the fallback branch.
        optimal_k = scorer._compute_elbow_point([1, 2, 3], [10.0, 9.0, 8.0])
        assert optimal_k in [1, 2, 3]


class TestIsolationForestAnomalyScorer:
    def test_fit_score_1d(self, residuals_1d):
        scorer = IsolationForestAnomalyScorer(contamination=0.1, n_estimators=50)
        scorer.fit(residuals_1d)
        scores = scorer.score(residuals_1d)

        assert scores.shape == (200,)
        assert scores.dtype == np.float64

    def test_fit_score_2d(self, residuals_2d):
        scorer = IsolationForestAnomalyScorer(contamination=0.1, n_estimators=50)
        scorer.fit(residuals_2d)
        scores = scorer.score(residuals_2d)

        assert scores.shape == (200,)
        assert scores.dtype == np.float64

    def test_score_before_fit_raises(self, residuals_1d):
        scorer = IsolationForestAnomalyScorer()
        with pytest.raises(ValueError, match="fit before scoring"):
            scorer.score(residuals_1d)


class TestKMeansElbowEdgeCases:
    """Cover edge-case branches in _compute_elbow_point / _find_elbow_threshold."""

    def test_compute_elbow_few_k_values(self):
        scorer = KMeansAnomalyScorer()
        result = scorer._compute_elbow_point([2, 3], [10.0, 5.0])
        assert result in [2, 3]

    def test_compute_elbow_zero_inertia(self):
        scorer = KMeansAnomalyScorer(k_min=1, k_max=4)
        result = scorer._compute_elbow_point([1, 2, 3, 4], [0.0, 5.0, 3.0, 1.0])
        assert 1 <= result <= 4

    def test_compute_elbow_empty_inertias(self):
        scorer = KMeansAnomalyScorer(k_min=1, k_max=3)
        result = scorer._compute_elbow_point([1, 2, 3], [])
        assert result == 1

    def test_compute_elbow_single_decrease(self):
        scorer = KMeansAnomalyScorer(k_min=1, k_max=3)
        result = scorer._compute_elbow_point([1, 2, 3], [10.0, 5.0])
        assert 1 <= result <= 3

    def test_find_elbow_threshold_empty(self):
        scorer = KMeansAnomalyScorer(n_clusters=3)
        result = scorer._find_elbow_threshold([1, 2, 3], [])
        assert result == 1

    def test_find_elbow_threshold_below(self):
        scorer = KMeansAnomalyScorer(k_min=1, k_max=5)
        result = scorer._find_elbow_threshold([1, 2, 3, 4, 5], [50.0, 20.0, 2.0, 1.0])
        assert 1 <= result <= 5

    def test_find_elbow_threshold_all_above(self):
        scorer = KMeansAnomalyScorer(k_min=1, k_max=3)
        result = scorer._find_elbow_threshold([1, 2, 3], [50.0, 30.0])
        assert 1 <= result <= 3


class TestIsolationForestMaxSamples:
    """Cover the float and int ``max_samples`` branches."""

    def test_float_max_samples(self, residuals_1d):
        scorer = IsolationForestAnomalyScorer(
            contamination=0.1, n_estimators=10, max_samples=0.5
        )
        scorer.fit(residuals_1d)
        scores = scorer.score(residuals_1d)
        assert scores.shape == (200,)

    def test_int_max_samples(self, residuals_1d):
        scorer = IsolationForestAnomalyScorer(
            contamination=0.1, n_estimators=10, max_samples=64
        )
        scorer.fit(residuals_1d)
        scores = scorer.score(residuals_1d)
        assert scores.shape == (200,)


class TestVendorsEdgeCases:
    """Cover defensive branches in _vendors.py."""

    def test_build_tree_constant_feature(self):
        """All values identical in every feature triggers the lo==hi guard."""
        rng = np.random.RandomState(0)
        X = np.ones((20, 2))
        tree = _build_tree(X, depth=0, max_depth=8, rng=rng)
        assert tree.is_leaf
        assert tree.size == 20

    def test_average_path_length_single_sample(self):
        """c(n) == 0 for n <= 1, exercising the cn==0 guard in _score_samples."""
        assert _average_path_length(0) == 0.0
        assert _average_path_length(1) == 0.0

    def test_isolation_forest_single_sample(self):
        """Fitting with max_samples=1 forces c(n)==0 path."""
        X = np.array([[1.0], [2.0], [3.0]])
        forest = IsolationForest(
            n_estimators=5, max_samples=1, random_state=0, contamination=0.1
        )
        forest.fit(X)
        scores = forest.decision_function(X)
        assert scores.shape == (3,)

    def test_standard_scaler_zero_variance(self):
        """Constant column should not produce NaN after scaling."""
        X = np.array([[1.0, 5.0], [1.0, 6.0], [1.0, 7.0]])
        scaler = StandardScaler()
        out = scaler.fit_transform(X)
        assert not np.any(np.isnan(out))
        np.testing.assert_allclose(out[:, 0], 0.0)


class TestNormAnomalyScorer:
    def test_fit_score_1d(self, residuals_1d):
        scorer = NormAnomalyScorer()
        scorer.fit(residuals_1d)
        scores = scorer.score(residuals_1d)

        assert scores.shape == (200,)
        assert scores.dtype == np.float64
        assert np.all(scores >= 0)

    def test_fit_score_2d(self, residuals_2d):
        scorer = NormAnomalyScorer()
        scorer.fit(residuals_2d)
        scores = scorer.score(residuals_2d)

        assert scores.shape == (200,)
        assert scores.dtype == np.float64
        assert np.all(scores >= 0)

    def test_l1_norm(self, residuals_2d):
        scorer = NormAnomalyScorer(ord=1)
        scorer.fit(residuals_2d)
        scores = scorer.score(residuals_2d)

        expected = np.linalg.norm(residuals_2d, ord=1, axis=1)
        np.testing.assert_allclose(scores, expected)
