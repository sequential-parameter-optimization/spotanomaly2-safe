# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Anomaly scorers based on residual analysis."""

from typing import Any, Optional

import numpy as np
from spotanomaly2_safe.scoring._vendors import IsolationForest, KMeans, StandardScaler


class KMeansAnomalyScorer:
    """Anomaly scorer based on K-Means clustering of residuals.

    Fits a K-Means model on training residuals (after standard scaling),
    then scores each sample as the **minimum Euclidean distance** to the
    nearest cluster centre.  High distance → high anomaly score.

    Supports automatic cluster-count selection via the Elbow Method
    (``auto_select_k=True``), which evaluates inertia for
    ``k in [k_min, k_max]`` and picks the *elbow* point using the maximum
    of the second derivative of the inertia curve.

    Args:
        n_clusters: Number of clusters.  Ignored when ``auto_select_k=True``.
        window: Window size for aggregating residuals (reserved, not yet used).
        component_wise: Score each output component separately (reserved).
        auto_select_k: If ``True``, select ``n_clusters`` automatically via
            the Elbow Method before fitting.
        k_min: Minimum K to evaluate when ``auto_select_k=True``.
        k_max: Maximum K to evaluate when ``auto_select_k=True``.

    Attributes:
        kmeans: The fitted :class:`~spotanomaly2_safe.scoring._vendors.KMeans`
            instance.  ``None`` before :meth:`fit`.
        scaler: The fitted
            :class:`~spotanomaly2_safe.scoring._vendors.StandardScaler`
            instance.  ``None`` before :meth:`fit`.
        elbow_results: Dictionary with Elbow Method diagnostics when
            ``auto_select_k=True``.  Keys: ``k_values``, ``inertias``,
            ``optimal_k``.

    Examples:
        Fit on 1-D residuals, then score a test batch:

        >>> import numpy as np
        >>> from spotanomaly2_safe import KMeansAnomalyScorer
        >>> rng = np.random.default_rng(0)
        >>> residuals_train = rng.normal(0, 1, size=(300, 1))
        >>> scorer = KMeansAnomalyScorer(n_clusters=3)
        >>> scorer.fit(residuals_train)
        >>> scores = scorer.score(residuals_train[:5])
        >>> scores.shape
        (5,)

        Automatic cluster selection with the Elbow Method:

        >>> scorer_auto = KMeansAnomalyScorer(auto_select_k=True, k_min=2, k_max=8)
        >>> scorer_auto.fit(residuals_train)
        >>> scorer_auto.elbow_results["optimal_k"]  # doctest: +SKIP
        3
    """

    def __init__(
        self,
        n_clusters: int = 3,
        window: int = 1,
        component_wise: bool = False,
        auto_select_k: bool = False,
        k_min: int = 1,
        k_max: int = 10,
    ):
        self.n_clusters = n_clusters
        self.window = window
        self.component_wise = component_wise
        self.auto_select_k = auto_select_k
        self.k_min = k_min
        self.k_max = k_max
        self.kmeans: Optional[KMeans] = None
        self.scaler: Optional[StandardScaler] = None
        self.elbow_results: Optional[dict[str, Any]] = None

    def _find_optimal_k_elbow(
        self, residuals_scaled: np.ndarray
    ) -> tuple[int, dict[str, Any]]:
        """Find optimal K using the Elbow Method.

        Evaluates inertia for each K in ``[k_min, k_max]`` and selects the
        elbow point (maximum of the second derivative of the inertia curve).

        Args:
            residuals_scaled: Scaled training residuals of shape
                ``(n_samples, n_features)``.

        Returns:
            Tuple ``(optimal_k, results)`` where ``results`` is a dict with
            keys ``k_values`` (list[int]), ``inertias`` (list[float]), and
            ``optimal_k`` (int).
        """
        k_values = list(range(self.k_min, self.k_max + 1))
        inertias = []

        for k in k_values:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(residuals_scaled)
            inertias.append(kmeans.inertia_)

        optimal_k = self._compute_elbow_point(k_values, inertias)

        results = {"k_values": k_values, "inertias": inertias, "optimal_k": optimal_k}

        return optimal_k, results

    def _compute_elbow_point(self, k_values: list[int], inertias: list[float]) -> int:
        """Compute the elbow point from inertia values.

        Uses the rate of change (first derivative approximation) to find
        the point where the curve bends most significantly.

        Args:
            k_values: List of K values tested.
            inertias: Corresponding inertia values.

        Returns:
            Optimal K value (elbow point), clamped to ``[k_min, k_max]``.
        """
        if len(k_values) < 3:
            return k_values[len(k_values) // 2] if k_values else self.n_clusters

        decreases = []
        for i in range(1, len(inertias)):
            if inertias[i - 1] > 0:
                pct_decrease = (inertias[i - 1] - inertias[i]) / inertias[i - 1] * 100
                decreases.append(pct_decrease)
            else:
                decreases.append(0.0)

        if len(decreases) == 0:
            return k_values[0]

        # Find the point with maximum change in decrease rate
        # (i.e., where the second derivative is maximum)
        if len(decreases) >= 2:
            second_derivatives = []
            for i in range(1, len(decreases)):
                second_derivatives.append(decreases[i - 1] - decreases[i])

            if second_derivatives:
                max_bend_idx = np.argmax(second_derivatives)
                optimal_k = k_values[max_bend_idx + 1]
            else:  # pragma: no cover – second_derivatives is always non-empty here
                optimal_k = self._find_elbow_threshold(k_values, decreases)
        else:
            optimal_k = self._find_elbow_threshold(k_values, decreases)

        optimal_k = max(self.k_min, min(optimal_k, self.k_max))

        return optimal_k

    def _find_elbow_threshold(self, k_values: list[int], decreases: list[float]) -> int:
        """Find elbow using threshold-based method.

        Returns the first K where the percentage decrease drops below
        10 % of the maximum observed decrease (or 0.5 %, whichever is
        greater).  Falls back to the K with the highest decrease if no
        threshold crossing is found.

        Args:
            k_values: List of K values tested.
            decreases: Percentage decrease between consecutive K values.

        Returns:
            Optimal K value.
        """
        if not decreases:
            return k_values[0] if k_values else self.n_clusters

        max_decrease = max(decreases) if decreases else 1.0
        threshold = max(0.5, max_decrease * 0.1)

        for i, decrease in enumerate(decreases):
            if decrease < threshold:
                return k_values[i + 1]

        max_decrease_idx = np.argmax(decreases)
        return k_values[max_decrease_idx + 1]

    def fit(self, residuals: np.ndarray) -> None:
        """Fit the K-Means model on training residuals.

        Scales residuals with :class:`~spotanomaly2_safe.scoring._vendors.StandardScaler`,
        optionally selects K via the Elbow Method, then runs K-Means.

        Args:
            residuals: Training residuals of shape ``(n_samples,)`` or
                ``(n_samples, n_features)``.  1-D arrays are automatically
                reshaped to ``(n_samples, 1)``.

        Examples:
            >>> import numpy as np
            >>> from spotanomaly2_safe import KMeansAnomalyScorer
            >>> scorer = KMeansAnomalyScorer(n_clusters=4)
            >>> scorer.fit(np.random.default_rng(1).normal(size=(200, 3)))
            >>> scorer.kmeans is not None
            True
        """
        if len(residuals.shape) == 1:
            residuals = residuals.reshape(-1, 1)

        self.scaler = StandardScaler()
        residuals_scaled = self.scaler.fit_transform(residuals)

        if self.auto_select_k:
            optimal_k, elbow_results = self._find_optimal_k_elbow(residuals_scaled)
            self.n_clusters = optimal_k
            self.elbow_results = elbow_results

        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.kmeans.fit(residuals_scaled)

    def score(self, residuals: np.ndarray) -> np.ndarray:
        """Score residuals as distance to the nearest cluster centre.

        Args:
            residuals: Residuals of shape ``(n_samples,)`` or
                ``(n_samples, n_features)``.

        Returns:
            1-D float array of shape ``(n_samples,)`` with anomaly scores.
            Higher values indicate more anomalous behaviour.

        Raises:
            ValueError: If :meth:`fit` has not been called yet.

        Examples:
            >>> import numpy as np
            >>> from spotanomaly2_safe import KMeansAnomalyScorer
            >>> rng = np.random.default_rng(0)
            >>> scorer = KMeansAnomalyScorer(n_clusters=2)
            >>> scorer.fit(rng.normal(size=(200, 2)))
            >>> normal = rng.normal(size=(5, 2))
            >>> outlier = np.array([[100.0, 100.0]])
            >>> bool(scorer.score(outlier)[0] > scorer.score(normal).max())
            True
        """
        if self.kmeans is None or self.scaler is None:
            raise ValueError("Scorer must be fit before scoring")

        if len(residuals.shape) == 1:
            residuals = residuals.reshape(-1, 1)

        residuals_scaled = self.scaler.transform(residuals)
        distances = self.kmeans.transform(residuals_scaled)
        scores = distances.min(axis=1)

        return scores


class IsolationForestAnomalyScorer:
    """Anomaly scorer based on the Isolation Forest algorithm.

    Builds an ensemble of random isolation trees on training residuals.
    Each tree isolates samples by randomly selecting a feature and a split
    value.  Anomalies require fewer splits to isolate, yielding shorter
    average path lengths and therefore higher anomaly scores.

    Scores are the **negated** ``decision_function`` of the underlying
    :class:`~spotanomaly2_safe.scoring._vendors.IsolationForest`, so that
    *higher scores indicate more anomalous behaviour*, consistent with the
    other scorers in this package.

    Args:
        contamination: Expected proportion of outliers in the training data.
            Must be in ``(0, 0.5]``.  Controls the ``offset_`` used by
            ``decision_function``.
        n_estimators: Number of isolation trees to build.
        max_samples: Number of samples to draw for each tree.  ``"auto"``
            uses ``min(256, n_samples)``.
        random_state: Random seed for reproducibility.
        window: Window size for aggregating residuals (reserved, not yet used).
        component_wise: Score each output component separately (reserved).

    Attributes:
        isolation_forest: The fitted
            :class:`~spotanomaly2_safe.scoring._vendors.IsolationForest`
            instance.  ``None`` before :meth:`fit`.
        scaler: The fitted
            :class:`~spotanomaly2_safe.scoring._vendors.StandardScaler`
            instance.  ``None`` before :meth:`fit`.

    Examples:
        Fit on 2-D residuals, confirm outliers score higher:

        >>> import numpy as np
        >>> from spotanomaly2_safe import IsolationForestAnomalyScorer
        >>> rng = np.random.default_rng(42)
        >>> residuals_train = rng.normal(size=(300, 2))
        >>> scorer = IsolationForestAnomalyScorer(contamination=0.05, random_state=42)
        >>> scorer.fit(residuals_train)
        >>> outlier_score = scorer.score(np.array([[50.0, 50.0]]))
        >>> normal_score = scorer.score(np.array([[0.0, 0.0]]))
        >>> float(outlier_score[0]) > float(normal_score[0])
        True
    """

    def __init__(
        self,
        contamination: float = 0.1,
        n_estimators: int = 100,
        max_samples: str | int | float = "auto",
        random_state: int = 42,
        window: int = 1,
        component_wise: bool = False,
    ):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.window = window
        self.component_wise = component_wise
        self.isolation_forest: Optional[IsolationForest] = None
        self.scaler: Optional[StandardScaler] = None

    def fit(self, residuals: np.ndarray) -> None:
        """Fit the Isolation Forest model on training residuals.

        Scales residuals with
        :class:`~spotanomaly2_safe.scoring._vendors.StandardScaler` before
        fitting the forest, so the model is invariant to the scale of
        individual features.

        Args:
            residuals: Training residuals of shape ``(n_samples,)`` or
                ``(n_samples, n_features)``.

        Examples:
            >>> import numpy as np
            >>> from spotanomaly2_safe import IsolationForestAnomalyScorer
            >>> scorer = IsolationForestAnomalyScorer(n_estimators=50, random_state=0)
            >>> scorer.fit(np.random.default_rng(0).normal(size=(200, 2)))
            >>> scorer.isolation_forest is not None
            True
        """
        if len(residuals.shape) == 1:
            residuals = residuals.reshape(-1, 1)

        self.scaler = StandardScaler()
        residuals_scaled = self.scaler.fit_transform(residuals)

        self.isolation_forest = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            random_state=self.random_state,
        )
        self.isolation_forest.fit(residuals_scaled)

    def score(self, residuals: np.ndarray) -> np.ndarray:
        """Score residuals using the Isolation Forest.

        The raw ``decision_function`` returns negative values for outliers
        and positive values for inliers.  This method **negates** those
        values so that *higher scores indicate more anomalous behaviour*.

        Args:
            residuals: Residuals of shape ``(n_samples,)`` or
                ``(n_samples, n_features)``.

        Returns:
            1-D float array of shape ``(n_samples,)``.

        Raises:
            ValueError: If :meth:`fit` has not been called yet.

        Examples:
            >>> import numpy as np
            >>> from spotanomaly2_safe import IsolationForestAnomalyScorer
            >>> rng = np.random.default_rng(7)
            >>> scorer = IsolationForestAnomalyScorer(random_state=7)
            >>> scorer.fit(rng.normal(size=(300,)))
            >>> scores = scorer.score(np.array([0.0, 1.0, 2.0]))
            >>> scores.shape
            (3,)
        """
        if self.isolation_forest is None or self.scaler is None:
            raise ValueError("Scorer must be fit before scoring")

        if len(residuals.shape) == 1:
            residuals = residuals.reshape(-1, 1)

        residuals_scaled = self.scaler.transform(residuals)

        # decision_function: negative = outlier, positive = inlier
        scores = self.isolation_forest.decision_function(residuals_scaled)

        # Negate to match convention: higher = more anomalous
        scores = -scores

        return scores


class NormAnomalyScorer:
    """Anomaly scorer based on the L_p norm of residuals.

    The simplest possible scorer: the anomaly score of a sample is the
    **L_p norm** of its residual vector.  No model is trained; the scorer
    is stateless (``fit`` is a no-op).

    This scorer is useful as a fast, interpretable baseline.  It works best
    when individual residual magnitudes are directly meaningful and the
    expected distribution is roughly symmetric around zero.

    Args:
        ord: Order of the norm.  Common values:

            * ``1`` — L1 (Manhattan) norm, sum of absolute residuals.
            * ``2`` — L2 (Euclidean) norm (default).  Sensitive to large
              single-step errors.

    Examples:
        1-D residuals (scalar forecasting errors):

        >>> import numpy as np
        >>> from spotanomaly2_safe import NormAnomalyScorer
        >>> scorer = NormAnomalyScorer(ord=2)
        >>> scorer.fit(np.zeros(100))  # no-op
        >>> residuals = np.array([-3.0, 0.5, 0.1, 10.0])
        >>> scorer.score(residuals)
        array([ 3. ,  0.5,  0.1, 10. ])

        Multi-output residuals:

        >>> residuals_2d = np.array([[1.0, 0.0], [3.0, 4.0], [0.1, 0.2]])
        >>> NormAnomalyScorer(ord=2).score(residuals_2d)
        array([1.        , 5.        , 0.2236...])
    """

    def __init__(self, ord: int = 2):
        self.ord = ord

    def fit(self, residuals: np.ndarray) -> None:
        """No-op — the norm scorer requires no training.

        Args:
            residuals: Ignored.  Present for API compatibility with other
                scorers.

        Examples:
            >>> from spotanomaly2_safe import NormAnomalyScorer
            >>> NormAnomalyScorer().fit(None)  # does nothing
        """
        pass

    def score(self, residuals: np.ndarray) -> np.ndarray:
        """Compute the L_p norm of each residual sample.

        Args:
            residuals: Residuals of shape ``(n_samples,)`` or
                ``(n_samples, n_features)``.  1-D arrays are treated as
                single-feature residuals.

        Returns:
            1-D float array of shape ``(n_samples,)`` with anomaly scores.

        Examples:
            >>> import numpy as np
            >>> from spotanomaly2_safe import NormAnomalyScorer
            >>> scorer = NormAnomalyScorer(ord=1)
            >>> scorer.score(np.array([[1.0, -2.0], [0.5, 0.5]]))
            array([3., 1.])
        """
        if len(residuals.shape) == 1:
            residuals = residuals.reshape(-1, 1)

        scores = np.linalg.norm(residuals, ord=self.ord, axis=1)

        return scores
