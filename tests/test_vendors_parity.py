# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Parity tests: vendored numpy-only re-implementations vs scikit-learn.

The ``spotanomaly2_safe.scoring._vendors`` module ships hand-rolled
``StandardScaler``, ``KMeans`` (k-means++) and ``IsolationForest`` (Liu,
Ting & Zhou 2008) so the library can stay sklearn-free.  These tests
fit both implementations on the same fixed-seed data and assert their
outputs match within a small numerical tolerance.

Why parity tests matter here
----------------------------
This is the EU-AI-Act-oriented sibling of the SpotAnomaly stack.  The
audit story is: "we use Liu/Ting/Zhou 2008 and the textbook
k-means++ -- here is a parity proof against the canonical
implementation."  Without these tests the only check on the vendored
algorithms is transitive (via the high-level scorer tests).

sklearn is **not** a declared dependency of this package, so the tests
``pytest.importorskip`` rather than fail when it is absent.
"""

from __future__ import annotations

import numpy as np
import pytest

from spotanomaly2_safe.scoring._vendors import (
    IsolationForest as VendorIsolationForest,
)
from spotanomaly2_safe.scoring._vendors import (
    KMeans as VendorKMeans,
)
from spotanomaly2_safe.scoring._vendors import (
    StandardScaler as VendorStandardScaler,
)


# Import sklearn lazily / optionally.
sklearn = pytest.importorskip(
    "sklearn",
    reason=(
        "sklearn is not a declared dep of spotanomaly2-safe.  Parity tests "
        "are best-effort -- install sklearn locally to run them."
    ),
)


# ---------------------------------------------------------------------------
# StandardScaler parity
# ---------------------------------------------------------------------------


class TestStandardScalerParity:
    """Vendored StandardScaler is a pure z-score; should match sklearn exactly."""

    def _make_data(self, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.normal(loc=[1.0, -2.0, 5.0], scale=[0.5, 2.0, 10.0], size=(200, 3))

    def test_means_match_sklearn(self):
        from sklearn.preprocessing import StandardScaler as SkScaler

        X = self._make_data()
        sk = SkScaler().fit(X)
        ours = VendorStandardScaler().fit(X)

        np.testing.assert_allclose(ours.mean_, sk.mean_, atol=1e-12, rtol=0)

    def test_scales_match_sklearn(self):
        from sklearn.preprocessing import StandardScaler as SkScaler

        X = self._make_data()
        sk = SkScaler().fit(X)
        ours = VendorStandardScaler().fit(X)

        # sklearn uses population std (ddof=0); we do too -- so values must agree.
        np.testing.assert_allclose(ours.scale_, sk.scale_, atol=1e-12, rtol=0)

    def test_fit_transform_matches_sklearn(self):
        from sklearn.preprocessing import StandardScaler as SkScaler

        X = self._make_data(seed=7)
        sk_out = SkScaler().fit_transform(X)
        our_out = VendorStandardScaler().fit_transform(X)

        np.testing.assert_allclose(our_out, sk_out, atol=1e-10, rtol=0)

    def test_transform_separate_call_matches_sklearn(self):
        from sklearn.preprocessing import StandardScaler as SkScaler

        X_train = self._make_data(seed=1)
        X_test = self._make_data(seed=2)
        sk = SkScaler().fit(X_train)
        ours = VendorStandardScaler().fit(X_train)

        np.testing.assert_allclose(
            ours.transform(X_test), sk.transform(X_test), atol=1e-10, rtol=0
        )

    def test_zero_variance_column_returns_zero(self):
        """sklearn replaces zero std with 1.0 internally; we do too.  Both
        should produce a column of zeros after scaling."""
        from sklearn.preprocessing import StandardScaler as SkScaler

        X = np.column_stack(
            [np.ones(50), np.linspace(0, 10, 50)]
        )  # first column has zero variance
        sk_out = SkScaler().fit_transform(X)
        our_out = VendorStandardScaler().fit_transform(X)

        np.testing.assert_allclose(our_out[:, 0], 0.0, atol=1e-12)
        np.testing.assert_allclose(our_out[:, 0], sk_out[:, 0], atol=1e-12)


# ---------------------------------------------------------------------------
# KMeans parity
# ---------------------------------------------------------------------------


def _make_blobs(n_per_cluster: int, centers: np.ndarray, std: float, seed: int):
    """Generate Gaussian blobs around ``centers`` (k, d) without depending on sklearn."""
    rng = np.random.default_rng(seed)
    parts = []
    for c in centers:
        parts.append(rng.normal(loc=c, scale=std, size=(n_per_cluster, c.shape[0])))
    X = np.vstack(parts)
    return X


def _sorted_centers(centers: np.ndarray) -> np.ndarray:
    """Sort centroids by their L2 norm so the comparison is label-permutation-invariant."""
    order = np.argsort(np.linalg.norm(centers, axis=1))
    return centers[order]


class TestKMeansParity:
    """KMeans is stochastic -- compare clusters up to a label permutation."""

    @pytest.fixture
    def blobs(self):
        centers = np.array([[-5.0, -5.0], [5.0, 5.0], [5.0, -5.0]])
        X = _make_blobs(n_per_cluster=80, centers=centers, std=0.5, seed=42)
        return X, centers

    def test_centroids_match_sklearn_up_to_label_permutation(self, blobs):
        from sklearn.cluster import KMeans as SkKMeans

        X, _ = blobs
        sk = SkKMeans(n_clusters=3, random_state=42, n_init=10).fit(X)
        ours = VendorKMeans(n_clusters=3, random_state=42, n_init=10).fit(X)

        sk_centers = _sorted_centers(sk.cluster_centers_)
        our_centers = _sorted_centers(ours.cluster_centers_)

        # Well-separated blobs -> both implementations recover the same centres.
        np.testing.assert_allclose(our_centers, sk_centers, atol=1e-2, rtol=0)

    def test_inertia_close_to_sklearn(self, blobs):
        from sklearn.cluster import KMeans as SkKMeans

        X, _ = blobs
        sk = SkKMeans(n_clusters=3, random_state=42, n_init=10).fit(X)
        ours = VendorKMeans(n_clusters=3, random_state=42, n_init=10).fit(X)

        # Same data, same k, same n_init -> inertias should be within 5 %.
        # (Initialisation seeds differ slightly between numpy.random.RandomState
        # and sklearn's internal RNG, so do not expect bit-exact equality.)
        rel = abs(ours.inertia_ - sk.inertia_) / sk.inertia_
        assert rel < 0.05, (
            f"Vendor inertia diverged: ours={ours.inertia_:.4f} vs "
            f"sk={sk.inertia_:.4f} (relative gap {rel:.3%})"
        )

    def test_cluster_assignments_agree_up_to_permutation(self, blobs):
        from sklearn.cluster import KMeans as SkKMeans

        X, _ = blobs
        sk = SkKMeans(n_clusters=3, random_state=42, n_init=10).fit(X)
        ours = VendorKMeans(n_clusters=3, random_state=42, n_init=10).fit(X)

        # Argmin over the transform matrix gives the cluster assignment.
        sk_labels = sk.predict(X)
        our_labels = ours.transform(X).argmin(axis=1)

        # On clean blobs, both must agree on the *partition*: same Rand-index
        # neighbours.  Build a contingency table and assert the dominant
        # assignment per sklearn cluster is unambiguous.
        contingency = np.zeros((3, 3), dtype=int)
        for s, o in zip(sk_labels, our_labels):
            contingency[s, o] += 1
        # Each sklearn cluster should map cleanly to one vendor cluster.
        for row in contingency:
            assert row.max() / row.sum() > 0.95


# ---------------------------------------------------------------------------
# IsolationForest parity
# ---------------------------------------------------------------------------


class TestIsolationForestParity:
    """IsolationForest is heavily stochastic; require top-k Jaccard overlap."""

    @pytest.fixture
    def inlier_outlier_2d(self):
        rng = np.random.default_rng(42)
        n_inliers, n_outliers = 190, 10
        inliers = rng.normal(loc=0.0, scale=1.0, size=(n_inliers, 2))
        outliers = rng.uniform(low=-10.0, high=10.0, size=(n_outliers, 2))
        # Filter outliers to make them actually extreme.
        norms = np.linalg.norm(outliers, axis=1)
        outliers = outliers[norms > 5.0]
        # Top up to 10 outliers if filter removed some.
        while outliers.shape[0] < 10:
            extra = rng.uniform(low=-10.0, high=10.0, size=(1, 2))
            if np.linalg.norm(extra) > 5.0:
                outliers = np.vstack([outliers, extra])
        outliers = outliers[:10]
        X = np.vstack([inliers, outliers])
        # Shuffle so position is uncorrelated with class.
        idx = rng.permutation(X.shape[0])
        return X[idx]

    def test_top_5_percent_jaccard_overlap(self, inlier_outlier_2d):
        """Top 5 % of anomaly scores must overlap ≥ 80 % (Jaccard) with sklearn."""
        from sklearn.ensemble import IsolationForest as SkIF

        X = inlier_outlier_2d

        sk = SkIF(
            n_estimators=50, contamination=0.05, random_state=42, max_samples=128
        ).fit(X)
        ours = VendorIsolationForest(
            n_estimators=50, contamination=0.05, random_state=42, max_samples=128
        ).fit(X)

        # Both expose decision_function: negative = outlier, positive = inlier.
        # We want the *most anomalous* samples, i.e. the smallest df values.
        sk_scores = sk.decision_function(X)
        our_scores = ours.decision_function(X)

        n_top = max(1, int(round(0.05 * X.shape[0])))
        sk_top = set(np.argsort(sk_scores)[:n_top].tolist())
        our_top = set(np.argsort(our_scores)[:n_top].tolist())

        inter = len(sk_top & our_top)
        union = len(sk_top | our_top)
        jaccard = inter / union if union else 1.0

        assert jaccard >= 0.8, (
            f"Top-5% anomaly set Jaccard with sklearn IF dropped to "
            f"{jaccard:.2f}; expected >= 0.80.  This indicates a real "
            f"divergence in the vendored Liu/Ting/Zhou implementation."
        )

    def test_decision_function_sign_agrees_for_clear_outlier(self, inlier_outlier_2d):
        """Both implementations must agree that an obvious outlier
        ((50, 50)) has negative decision_function."""
        from sklearn.ensemble import IsolationForest as SkIF

        X = inlier_outlier_2d
        sk = SkIF(n_estimators=50, contamination=0.05, random_state=42).fit(X)
        ours = VendorIsolationForest(
            n_estimators=50, contamination=0.05, random_state=42
        ).fit(X)

        far = np.array([[50.0, 50.0]])
        assert sk.decision_function(far)[0] < 0
        assert ours.decision_function(far)[0] < 0

    def test_pearson_correlation_with_sklearn_scores(self, inlier_outlier_2d):
        """Across all rows, vendor and sklearn anomaly scores must be
        strongly positively correlated."""
        from sklearn.ensemble import IsolationForest as SkIF

        X = inlier_outlier_2d
        sk = SkIF(
            n_estimators=50, contamination=0.05, random_state=42, max_samples=128
        ).fit(X)
        ours = VendorIsolationForest(
            n_estimators=50, contamination=0.05, random_state=42, max_samples=128
        ).fit(X)

        sk_scores = sk.decision_function(X)
        our_scores = ours.decision_function(X)

        # Pearson correlation
        corr = np.corrcoef(sk_scores, our_scores)[0, 1]
        assert corr > 0.6, (
            f"Vendor IF decision_function correlation with sklearn fell to "
            f"{corr:.3f}; expected > 0.6."
        )


