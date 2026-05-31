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

    @pytest.mark.parametrize("p", [1, 2, 4, np.inf])
    def test_lp_norm_matches_numpy(self, residuals_2d, p):
        """For every supported p, score == np.linalg.norm(., ord=p, axis=1)."""
        scorer = NormAnomalyScorer(ord=p)
        scores = scorer.score(residuals_2d)

        expected = np.linalg.norm(residuals_2d, ord=p, axis=1)
        np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-12)
        assert scores.shape == (200,)


# ---------------------------------------------------------------------------
# Edge-case contract tests (NaN/Inf, constant, empty, degenerate parameters).
#
# These pin the actual observed behaviour as of 2026-05.  Several of them
# document **deviations** from the README/CLAUDE.md "Input NaN/Inf on
# residuals is a user-facing error" claim:
#
#   * KMeansAnomalyScorer.fit raises ValueError("probabilities contain NaN")
#     from k-means++ initialisation -- a leaky abstraction but it *does* fail
#     loudly, so the contract is met.
#   * IsolationForestAnomalyScorer.fit raises OverflowError from rng.uniform
#     when the residual range contains inf -- ditto.
#   * NormAnomalyScorer **silently propagates NaN/Inf** through its score
#     output.  This violates the documented contract; an xfail-marked test
#     captures the audit gap so it shows up in CI.
# ---------------------------------------------------------------------------


class TestNanInfContract:
    """Document NaN/Inf handling for each scorer."""

    @pytest.fixture
    def nan_residuals(self):
        return np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]])

    @pytest.fixture
    def inf_residuals(self):
        return np.array([[1.0, np.inf], [2.0, 3.0], [4.0, 5.0]])

    def test_kmeans_raises_on_nan(self, nan_residuals):
        """KMeans++ produces NaN probabilities when residuals contain NaN."""
        scorer = KMeansAnomalyScorer(n_clusters=2)
        with pytest.raises(ValueError, match="(probabilities|NaN)"):
            scorer.fit(nan_residuals)

    def test_kmeans_raises_on_inf(self, inf_residuals):
        """Inf in residuals also breaks k-means++ probability normalisation."""
        scorer = KMeansAnomalyScorer(n_clusters=2)
        with pytest.raises((ValueError, OverflowError)):
            scorer.fit(inf_residuals)

    def test_isolation_forest_raises_on_nan(self, nan_residuals):
        """IF's split-value sampling fails on NaN range bounds."""
        scorer = IsolationForestAnomalyScorer(n_estimators=5, random_state=0)
        with pytest.raises((ValueError, OverflowError)):
            scorer.fit(nan_residuals)

    def test_isolation_forest_raises_on_inf(self, inf_residuals):
        """``rng.uniform(-inf, inf)`` overflows -> OverflowError."""
        scorer = IsolationForestAnomalyScorer(n_estimators=5, random_state=0)
        with pytest.raises((ValueError, OverflowError)):
            scorer.fit(inf_residuals)

    @pytest.mark.xfail(
        reason=(
            "NormAnomalyScorer silently propagates NaN/Inf through to the "
            "anomaly scores instead of raising.  The library docs claim "
            "'Input NaN/Inf on residuals is a user-facing error'; the Norm "
            "scorer does not enforce that contract.  Remove this xfail when "
            "NormAnomalyScorer.score grows an explicit non-finite check."
        ),
        strict=True,
    )
    def test_norm_should_raise_on_nan(self, nan_residuals):
        scorer = NormAnomalyScorer()
        with pytest.raises((ValueError, RuntimeError)):
            scorer.score(nan_residuals)

    def test_norm_propagates_nan_today(self, nan_residuals):
        """Document the current (non-ideal) behaviour: NaN flows through."""
        scorer = NormAnomalyScorer()
        scores = scorer.score(nan_residuals)
        assert np.isnan(scores[0]), "NaN should propagate from the row with NaN"
        assert np.isfinite(scores[1])
        assert np.isfinite(scores[2])

    def test_norm_propagates_inf_today(self, inf_residuals):
        scorer = NormAnomalyScorer()
        scores = scorer.score(inf_residuals)
        assert np.isinf(scores[0])


class TestConstantResiduals:
    """Zero-variance residuals -- scorers must not produce NaN scores."""

    @pytest.fixture
    def const_residuals(self):
        return np.ones((100, 2))

    def test_norm_handles_constant(self, const_residuals):
        """NormScorer returns a constant non-NaN score for constant input."""
        scorer = NormAnomalyScorer(ord=2)
        scorer.fit(const_residuals)
        scores = scorer.score(const_residuals)

        assert scores.shape == (100,)
        assert not np.any(np.isnan(scores))
        np.testing.assert_allclose(scores, np.sqrt(2.0))

    def test_isolation_forest_handles_constant(self, const_residuals):
        """IF returns finite (zero-ish) scores for constant input."""
        scorer = IsolationForestAnomalyScorer(
            n_estimators=10, random_state=0, contamination=0.1
        )
        scorer.fit(const_residuals)
        scores = scorer.score(const_residuals)

        assert scores.shape == (100,)
        assert np.all(np.isfinite(scores))

    def test_kmeans_crashes_on_constant_input(self, const_residuals):
        """Constant residuals -> StandardScaler yields zero distances ->
        k-means++ produces NaN probabilities and raises."""
        scorer = KMeansAnomalyScorer(n_clusters=3)
        with pytest.raises(ValueError, match="(probabilities|NaN)"):
            scorer.fit(const_residuals)


class TestEmptyInput:
    """Empty residual arrays -- behaviour is undocumented; pin what we see."""

    @pytest.fixture
    def empty_residuals(self):
        return np.empty((0, 2))

    def test_norm_handles_empty(self, empty_residuals):
        """NormScorer is stateless and returns an empty score array."""
        scorer = NormAnomalyScorer()
        scorer.fit(empty_residuals)
        scores = scorer.score(empty_residuals)
        assert scores.shape == (0,)

    def test_kmeans_raises_on_empty(self, empty_residuals):
        """KMeans++ cannot pick an initial centre from zero samples."""
        scorer = KMeansAnomalyScorer(n_clusters=3)
        with pytest.raises((ValueError, IndexError)):
            scorer.fit(empty_residuals)

    def test_isolation_forest_raises_on_empty(self, empty_residuals):
        """IF cannot sample an initial split from zero rows."""
        scorer = IsolationForestAnomalyScorer(n_estimators=5)
        with pytest.raises((ValueError, IndexError)):
            scorer.fit(empty_residuals)


class TestDegenerateConfigs:
    """Edge-case constructor arguments -- documented failure modes."""

    def test_kmeans_more_clusters_than_samples_raises(self):
        """n_clusters > n_samples -> k-means++ cannot place the
        ``n_clusters``-th centre (dist_sq sums to zero).  Documented
        failure mode."""
        residuals = np.array([[1.0], [2.0], [3.0]])
        scorer = KMeansAnomalyScorer(n_clusters=10)
        with pytest.raises(ValueError, match="(probabilities|NaN)"):
            scorer.fit(residuals)

    def test_isolation_forest_degenerate_n_estimators_max_samples(self):
        """n_estimators=1, max_samples=1 is degenerate but valid -- IF
        must still return finite scores."""
        rng = np.random.default_rng(0)
        residuals = rng.normal(size=(50, 2))
        scorer = IsolationForestAnomalyScorer(
            n_estimators=1, max_samples=1, random_state=0
        )
        scorer.fit(residuals)
        scores = scorer.score(residuals)

        assert scores.shape == (50,)
        assert np.all(np.isfinite(scores))


class TestKMeansAutoSelectKBimodal:
    """The Elbow Method should detect 2 clusters in deliberately bimodal data."""

    def test_bimodal_residuals_pick_k_2(self):
        rng = np.random.default_rng(123)
        # Two well-separated Gaussian clouds in 1-D.
        cluster_a = rng.normal(loc=-5.0, scale=0.3, size=(300, 1))
        cluster_b = rng.normal(loc=5.0, scale=0.3, size=(300, 1))
        residuals = np.vstack([cluster_a, cluster_b])

        scorer = KMeansAnomalyScorer(auto_select_k=True, k_min=1, k_max=8)
        scorer.fit(residuals)

        # Elbow heuristic on bimodal data must pick k=2.  We pin the exact
        # value since the inertia curve is unambiguous here.
        assert scorer.n_clusters == 2, (
            f"Elbow should pick k=2 on clearly bimodal data, got "
            f"{scorer.n_clusters}.  Inertias: {scorer.elbow_results['inertias']}"
        )
        assert scorer.elbow_results["optimal_k"] == 2


class TestDeterminism:
    """Safety-critical contract: scorers must be reproducible run-to-run.

    ``MODEL_CARD.md`` / ``CLAUDE.md`` mandate determinism (``random_state=42``
    default).  Two independently-constructed scorers fit + scored on identical
    data must produce **bit-identical** scores.  Parity-vs-sklearn (in
    ``test_vendors_parity.py``) proves correctness, not run-to-run stability;
    these tests pin the stability contract directly.
    """

    def test_kmeans_is_deterministic(self, residuals_2d):
        a = KMeansAnomalyScorer(n_clusters=3)
        b = KMeansAnomalyScorer(n_clusters=3)
        a.fit(residuals_2d)
        b.fit(residuals_2d)
        np.testing.assert_array_equal(a.score(residuals_2d), b.score(residuals_2d))

    def test_kmeans_auto_select_k_is_deterministic(self, residuals_2d):
        a = KMeansAnomalyScorer(auto_select_k=True, k_min=2, k_max=6)
        b = KMeansAnomalyScorer(auto_select_k=True, k_min=2, k_max=6)
        a.fit(residuals_2d)
        b.fit(residuals_2d)
        assert a.n_clusters == b.n_clusters
        np.testing.assert_array_equal(a.score(residuals_2d), b.score(residuals_2d))

    def test_isolation_forest_is_deterministic(self, residuals_2d):
        a = IsolationForestAnomalyScorer(n_estimators=50, random_state=42)
        b = IsolationForestAnomalyScorer(n_estimators=50, random_state=42)
        a.fit(residuals_2d)
        b.fit(residuals_2d)
        np.testing.assert_array_equal(a.score(residuals_2d), b.score(residuals_2d))

    def test_isolation_forest_repeated_scoring_is_stable(self, residuals_2d):
        """Scoring the same fitted forest twice yields identical scores."""
        scorer = IsolationForestAnomalyScorer(n_estimators=50, random_state=42)
        scorer.fit(residuals_2d)
        np.testing.assert_array_equal(
            scorer.score(residuals_2d), scorer.score(residuals_2d)
        )

    def test_isolation_forest_seed_actually_matters(self, residuals_2d):
        """Different ``random_state`` values must produce different scores,
        proving the seed is wired through (not silently ignored)."""
        a = IsolationForestAnomalyScorer(n_estimators=50, random_state=1)
        b = IsolationForestAnomalyScorer(n_estimators=50, random_state=2)
        a.fit(residuals_2d)
        b.fit(residuals_2d)
        assert not np.array_equal(a.score(residuals_2d), b.score(residuals_2d))


class TestScoreOrdering:
    """Obvious outliers must score strictly higher than every inlier.

    These assertions also exist in the scorer docstrings, but the default
    ``uv run pytest`` run does **not** pass ``--doctest-modules`` (see
    ``[tool.pytest.ini_options]``), so a score-polarity regression would
    otherwise pass CI unnoticed.  Pin the ordering as real tests here.
    """

    def test_kmeans_outlier_scores_higher(self, residuals_2d):
        scorer = KMeansAnomalyScorer(n_clusters=3)
        scorer.fit(residuals_2d)
        inliers = scorer.score(residuals_2d)
        outlier = scorer.score(np.array([[100.0, 100.0, 100.0]]))
        assert outlier[0] > inliers.max()

    def test_isolation_forest_outlier_scores_higher(self, residuals_2d):
        scorer = IsolationForestAnomalyScorer(n_estimators=100, random_state=42)
        scorer.fit(residuals_2d)
        inliers = scorer.score(residuals_2d)
        outlier = scorer.score(np.array([[100.0, 100.0, 100.0]]))
        assert outlier[0] > inliers.max()

    def test_norm_outlier_scores_higher(self, residuals_2d):
        scorer = NormAnomalyScorer(ord=2)
        inliers = scorer.score(residuals_2d)
        outlier = scorer.score(np.array([[100.0, 100.0, 100.0]]))
        assert outlier[0] > inliers.max()


class TestShapeEquivalence:
    """``score(x_1d)`` must equal ``score(x_1d.reshape(-1, 1))``.

    Every scorer reshapes 1-D input to ``(n, 1)`` internally; this guards
    that the two entry shapes stay interchangeable.
    """

    def test_kmeans_1d_equals_2d(self, residuals_1d):
        scorer = KMeansAnomalyScorer(n_clusters=3)
        scorer.fit(residuals_1d)
        np.testing.assert_array_equal(
            scorer.score(residuals_1d), scorer.score(residuals_1d.reshape(-1, 1))
        )

    def test_isolation_forest_1d_equals_2d(self, residuals_1d):
        scorer = IsolationForestAnomalyScorer(n_estimators=50, random_state=42)
        scorer.fit(residuals_1d)
        np.testing.assert_array_equal(
            scorer.score(residuals_1d), scorer.score(residuals_1d.reshape(-1, 1))
        )

    def test_norm_1d_equals_2d(self, residuals_1d):
        scorer = NormAnomalyScorer()
        np.testing.assert_array_equal(
            scorer.score(residuals_1d), scorer.score(residuals_1d.reshape(-1, 1))
        )


class TestReservedParams:
    """``window`` / ``component_wise`` are accepted but currently inert.

    Documents that passing the reserved knobs neither errors nor changes
    output, so the public constructor signature is safe to rely on.
    """

    def test_kmeans_accepts_reserved_params(self, residuals_2d):
        plain = KMeansAnomalyScorer(n_clusters=3)
        reserved = KMeansAnomalyScorer(n_clusters=3, window=5, component_wise=True)
        plain.fit(residuals_2d)
        reserved.fit(residuals_2d)
        np.testing.assert_array_equal(
            plain.score(residuals_2d), reserved.score(residuals_2d)
        )

    def test_isolation_forest_accepts_reserved_params(self, residuals_2d):
        plain = IsolationForestAnomalyScorer(n_estimators=10, random_state=0)
        reserved = IsolationForestAnomalyScorer(
            n_estimators=10, random_state=0, window=5, component_wise=True
        )
        plain.fit(residuals_2d)
        reserved.fit(residuals_2d)
        np.testing.assert_array_equal(
            plain.score(residuals_2d), reserved.score(residuals_2d)
        )
