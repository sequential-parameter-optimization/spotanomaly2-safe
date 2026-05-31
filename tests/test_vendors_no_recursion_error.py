# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pathological-input robustness tests for the vendored algorithms.

These tests do **not** require sklearn -- they only assert that the
vendored implementations terminate on degenerate inputs that would
otherwise blow the Python recursion stack.  Keep them separate from
``test_vendors_parity.py`` so they run unconditionally.
"""

from __future__ import annotations

import numpy as np

from spotanomaly2_safe.scoring._vendors import IsolationForest, KMeans, _build_tree


class TestIsolationForestNoRecursionError:
    """Recursive ``_build_tree`` must terminate on inputs where the
    lo == hi guard fires immediately, regardless of how many samples
    share the same value."""

    def test_all_identical_samples_terminates(self):
        """N copies of the same row -> tree stops at root (lo == hi)."""
        X = np.ones((300, 4))
        forest = IsolationForest(
            n_estimators=20, max_samples=128, random_state=0, contamination=0.1
        )
        # The fact that fit() returns without RecursionError is the assertion.
        forest.fit(X)
        scores = forest.decision_function(X)
        assert scores.shape == (300,)
        assert np.all(np.isfinite(scores))

    def test_two_rows_terminates(self):
        """Two distinct rows -> at most one split before all leaves are
        size-1, well below the recursion limit."""
        X = np.array([[0.0, 0.0], [1.0, 1.0]])
        forest = IsolationForest(
            n_estimators=5, max_samples=2, random_state=0, contamination=0.1
        )
        forest.fit(X)
        scores = forest.decision_function(X)
        assert scores.shape == (2,)
        assert np.all(np.isfinite(scores))

    def test_build_tree_directly_with_constant_input(self):
        """Exercise ``_build_tree`` directly with a constant feature
        across many rows -- the recursion must short-circuit at the
        ``lo == hi`` branch."""
        rng = np.random.RandomState(0)
        X = np.full((500, 3), 7.0)
        tree = _build_tree(X, depth=0, max_depth=20, rng=rng)
        assert tree.is_leaf
        assert tree.size == 500

    def test_max_depth_caps_recursion(self):
        """Even with non-degenerate data, max_depth bounds recursion."""
        rng = np.random.default_rng(0)
        X = rng.normal(size=(1000, 5))
        forest = IsolationForest(
            n_estimators=10, max_samples=256, random_state=0, contamination=0.1
        )
        forest.fit(X)
        scores = forest.decision_function(X)
        assert scores.shape == (1000,)
        assert np.all(np.isfinite(scores))


class TestKMeansRobustness:
    """The vendored KMeans must handle degenerate k values without
    looping forever."""

    def test_k_equals_1_is_global_mean(self):
        """k=1 -> single Lloyd step, centre is the data mean."""
        rng = np.random.default_rng(0)
        X = rng.normal(size=(100, 3))
        km = KMeans(n_clusters=1, random_state=0, n_init=3).fit(X)
        assert km.cluster_centers_ is not None
        np.testing.assert_allclose(
            km.cluster_centers_[0], X.mean(axis=0), atol=1e-10
        )

    def test_already_separated_data_converges_quickly(self):
        """Pre-separated blobs hit the tol-based early exit on iter 1."""
        rng = np.random.default_rng(0)
        a = rng.normal(loc=-10.0, scale=0.1, size=(50, 2))
        b = rng.normal(loc=10.0, scale=0.1, size=(50, 2))
        X = np.vstack([a, b])
        km = KMeans(n_clusters=2, random_state=0, n_init=5, max_iter=100).fit(X)
        # Centres are near (-10, -10) and (+10, +10) modulo permutation.
        norms = np.sort(np.linalg.norm(km.cluster_centers_, axis=1))
        assert abs(norms[0] - np.sqrt(2 * 100.0)) < 0.5
        assert abs(norms[1] - np.sqrt(2 * 100.0)) < 0.5
