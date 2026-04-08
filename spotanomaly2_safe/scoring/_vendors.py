# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Lightweight numpy-only reimplementations of StandardScaler, KMeans, and IsolationForest.

These replace the scikit-learn dependency, implementing only the API surface
used by the anomaly scorers in this package.

Algorithms:
- StandardScaler: column-wise z-score normalisation
- KMeans: Lloyd's algorithm with k-means++ initialisation (Arthur & Vassilvitskii 2007)
- IsolationForest: Liu, Ting & Zhou 2008, "Isolation-Based Anomaly Detection"
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# StandardScaler
# ---------------------------------------------------------------------------


class StandardScaler:
    """Column-wise z-score normalisation using population statistics."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> StandardScaler:
        self.mean_ = np.mean(X, axis=0)
        scale = np.std(X, axis=0)
        scale[scale == 0.0] = 1.0
        self.scale_ = scale
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.transform(X)


# ---------------------------------------------------------------------------
# KMeans
# ---------------------------------------------------------------------------


class KMeans:
    """K-means clustering with k-means++ initialisation.

    Runs Lloyd's algorithm ``n_init`` times and keeps the result with the
    lowest inertia (sum of squared distances to the nearest centre).
    """

    def __init__(
        self,
        n_clusters: int = 8,
        random_state: int | None = None,
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
    ) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.cluster_centers_: np.ndarray | None = None
        self.inertia_: float = np.inf

    # -- public API --------------------------------------------------------

    def fit(self, X: np.ndarray) -> KMeans:
        rng = np.random.RandomState(self.random_state)
        best_centers: np.ndarray | None = None
        best_inertia = np.inf

        for _ in range(self.n_init):
            centers = self._init_centers(X, rng)
            centers, inertia = self._lloyd(X, centers)
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers

        self.cluster_centers_ = best_centers
        self.inertia_ = best_inertia
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Euclidean distance from each sample to each cluster centre.

        Returns array of shape ``(n_samples, n_clusters)``.
        """
        return _euclidean_distances(X, self.cluster_centers_)

    # -- k-means++ initialisation ------------------------------------------

    def _init_centers(self, X: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
        n_samples, n_features = X.shape
        centers = np.empty((self.n_clusters, n_features), dtype=X.dtype)

        centers[0] = X[rng.randint(n_samples)]

        for c in range(1, self.n_clusters):
            dist_sq = _squared_distances(X, centers[:c]).min(axis=1)
            prob = dist_sq / dist_sq.sum()
            centers[c] = X[rng.choice(n_samples, p=prob)]

        return centers

    # -- Lloyd's algorithm -------------------------------------------------

    def _lloyd(self, X: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, float]:
        for _ in range(self.max_iter):
            sq_dists = _squared_distances(X, centers)
            labels = np.argmin(sq_dists, axis=1)

            new_centers = np.empty_like(centers)
            for k in range(self.n_clusters):
                members = X[labels == k]
                new_centers[k] = (
                    members.mean(axis=0) if len(members) > 0 else centers[k]
                )

            shift = np.sqrt(((new_centers - centers) ** 2).sum(axis=1)).max()
            centers = new_centers
            if shift < self.tol:
                break

        sq_dists = _squared_distances(X, centers)
        inertia = float(sq_dists.min(axis=1).sum())
        return centers, inertia


def _squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances, shape ``(n_samples, n_centres)``."""
    diff = X[:, np.newaxis, :] - centers[np.newaxis, :, :]
    return (diff**2).sum(axis=2)


def _euclidean_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return np.sqrt(_squared_distances(X, centers))


# ---------------------------------------------------------------------------
# Isolation Forest
# ---------------------------------------------------------------------------


def _average_path_length(n: int) -> float:
    """Average path length of unsuccessful search in a BST -- c(n) in Liu et al."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1) + np.euler_gamma) - 2.0 * (n - 1) / n


class _IsolationTree:
    """Single node in an isolation tree (recursive structure)."""

    __slots__ = ("feature", "split_value", "left", "right", "size")

    def __init__(self) -> None:
        self.feature: int = -1
        self.split_value: float = 0.0
        self.left: _IsolationTree | None = None
        self.right: _IsolationTree | None = None
        self.size: int = 0

    @property
    def is_leaf(self) -> bool:
        return self.left is None


def _build_tree(
    X: np.ndarray, depth: int, max_depth: int, rng: np.random.RandomState
) -> _IsolationTree:
    node = _IsolationTree()
    n_samples = X.shape[0]

    if depth >= max_depth or n_samples <= 1:
        node.size = n_samples
        return node

    feature = rng.randint(X.shape[1])
    col = X[:, feature]
    lo, hi = col.min(), col.max()

    if lo == hi:
        node.size = n_samples
        return node

    split = rng.uniform(lo, hi)
    left_mask = col < split

    node.feature = feature
    node.split_value = split
    node.left = _build_tree(X[left_mask], depth + 1, max_depth, rng)
    node.right = _build_tree(X[~left_mask], depth + 1, max_depth, rng)
    return node


def _path_lengths(
    X: np.ndarray,
    node: _IsolationTree,
    indices: np.ndarray,
    depths: np.ndarray,
    current_depth: int,
) -> None:
    """Vectorised path-length computation for a batch of samples."""
    if len(indices) == 0:
        return

    if node.is_leaf:
        depths[indices] = current_depth + _average_path_length(node.size)
        return

    vals = X[indices, node.feature]
    left_mask = vals < node.split_value
    _path_lengths(X, node.left, indices[left_mask], depths, current_depth + 1)
    _path_lengths(X, node.right, indices[~left_mask], depths, current_depth + 1)


class IsolationForest:
    """Isolation Forest anomaly detector (Liu, Ting & Zhou 2008).

    API-compatible with the subset of ``sklearn.ensemble.IsolationForest``
    used by the anomaly scorers in this package:

    * ``fit(X)``
    * ``decision_function(X)`` -- negative ⇒ outlier, positive ⇒ inlier
    """

    def __init__(
        self,
        contamination: float = 0.1,
        n_estimators: int = 100,
        max_samples: str | int | float = "auto",
        random_state: int | None = None,
    ) -> None:
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self._trees: list[_IsolationTree] = []
        self._max_samples: int = 0
        self.offset_: float = 0.0

    def fit(self, X: np.ndarray) -> IsolationForest:
        rng = np.random.RandomState(self.random_state)
        n_samples = X.shape[0]

        if self.max_samples == "auto":
            self._max_samples = min(256, n_samples)
        elif isinstance(self.max_samples, float):
            self._max_samples = int(self.max_samples * n_samples)
        else:
            self._max_samples = int(self.max_samples)

        max_depth = int(np.ceil(np.log2(max(self._max_samples, 2))))

        self._trees = []
        for _ in range(self.n_estimators):
            if self._max_samples < n_samples:
                idx = rng.choice(n_samples, size=self._max_samples, replace=False)
                subsample = X[idx]
            else:
                subsample = X.copy()
            self._trees.append(_build_tree(subsample, 0, max_depth, rng))

        scores = self._score_samples(X)
        self.offset_ = np.percentile(scores, 100.0 * self.contamination)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Anomaly score: negative ⇒ outlier, positive ⇒ inlier."""
        return self._score_samples(X) - self.offset_

    def _score_samples(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        total_depths = np.zeros(n_samples)
        all_indices = np.arange(n_samples)

        for tree in self._trees:
            depths = np.zeros(n_samples)
            _path_lengths(X, tree, all_indices, depths, 0)
            total_depths += depths

        avg_depths = total_depths / self.n_estimators
        cn = _average_path_length(self._max_samples)
        if cn == 0.0:
            return np.zeros(n_samples)
        return -(2.0 ** (-avg_depths / cn))
