# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Quantile-based score normalization."""

from typing import Optional

import numpy as np


class ScoreNormalizer:
    """Normalize anomaly scores to the ``[0, 1]`` range.

    Uses a quantile-based min-max strategy so that the bulk of *training*
    scores (those between the ``low_quantile`` and ``high_quantile``
    percentiles) maps to ``[0.01, 0.99]``.  Scores outside that range are
    clipped to ``[0, 1]``, and the mapping is extended by 20 % on each side
    to produce a smooth transition rather than a hard clip at the quantile
    boundaries.

    This class is stateful: call :meth:`fit` once on training scores, then
    call :meth:`transform` on any number of test batches.

    Args:
        normalization_quantile: The *high* quantile used for normalization
            (e.g. ``0.99``).  The low quantile is derived as
            ``1.0 - normalization_quantile`` (e.g. ``0.01``).  Defaults to
            ``0.99``.

    Attributes:
        normalization_quantile: The quantile value passed at construction.
        q_low: Lower quantile value computed during :meth:`fit`.
        q_high: Upper quantile value computed during :meth:`fit`.
        is_fitted: ``True`` after :meth:`fit` has been called successfully.

    Examples:
        Normalize training scores, then transform a held-out test set:

        >>> import numpy as np
        >>> from spotanomaly2_safe import ScoreNormalizer
        >>> rng = np.random.default_rng(42)
        >>> train_scores = rng.exponential(scale=1.0, size=1000)
        >>> normalizer = ScoreNormalizer(normalization_quantile=0.99)
        >>> normalizer.fit(train_scores)
        >>> test_scores = np.array([0.0, 1.0, 5.0, 10.0])
        >>> normalized = normalizer.transform(test_scores)
        >>> bool((normalized >= 0).all() and (normalized <= 1).all())
        True
    """

    def __init__(self, normalization_quantile: float = 0.99):
        self.normalization_quantile = normalization_quantile
        self.q_low: Optional[float] = None
        self.q_high: Optional[float] = None
        self.is_fitted: bool = False

    def fit(self, scores: np.ndarray) -> None:
        """Compute quantile boundaries from training scores.

        Handles the edge case of constant scores (all values equal) by
        storing ``q_low = q_high = constant``.  When :meth:`transform` is
        called on constant-fitted data it returns ``0.5`` for every sample.

        Args:
            scores: 1-D array of training anomaly scores.  Must be non-empty.

        Raises:
            ValueError: If ``scores`` is empty.

        Examples:
            >>> import numpy as np
            >>> from spotanomaly2_safe import ScoreNormalizer
            >>> normalizer = ScoreNormalizer(normalization_quantile=0.99)
            >>> normalizer.fit(np.linspace(0.0, 10.0, 500))
            >>> normalizer.is_fitted
            True
            >>> round(normalizer.q_low, 2), round(normalizer.q_high, 2)
            (0.1, 9.9)

            Constant input maps to ``0.5`` after transform:

            >>> normalizer2 = ScoreNormalizer()
            >>> normalizer2.fit(np.full(100, 3.14))
            >>> normalizer2.transform(np.array([3.14]))
            array([0.5])
        """
        scores = np.asarray(scores).flatten()

        if len(scores) == 0:
            raise ValueError("Cannot fit normalizer on empty scores")

        if np.all(scores == scores[0]):
            self.q_low = float(scores[0])
            self.q_high = float(scores[0])
            self.is_fitted = True
            return

        low_quantile = 1.0 - self.normalization_quantile
        self.q_low = float(np.quantile(scores, low_quantile))
        self.q_high = float(np.quantile(scores, self.normalization_quantile))

        if self.q_low >= self.q_high:
            self.q_low = float(np.min(scores))
            self.q_high = float(np.max(scores))
            if self.q_low >= self.q_high:  # pragma: no cover – guarded by early return
                self.q_high = self.q_low + 1e-10

        self.is_fitted = True

    def transform(self, scores: np.ndarray) -> np.ndarray:
        """Map scores to the ``[0, 1]`` range.

        The quantile interval ``[q_low, q_high]`` is first extended by 20 %
        on each side, then linearly mapped to ``[0.01, 0.99]``, and finally
        clipped to ``[0, 1]``.

        Args:
            scores: Array of anomaly scores to normalize.

        Returns:
            Float array of the same length as ``scores``, with every value
            in ``[0, 1]``.

        Raises:
            ValueError: If :meth:`fit` has not been called yet.

        Examples:
            >>> import numpy as np
            >>> from spotanomaly2_safe import ScoreNormalizer
            >>> normalizer = ScoreNormalizer()
            >>> normalizer.fit(np.linspace(0.0, 1.0, 200))
            >>> out = normalizer.transform(np.array([-1.0, 0.0, 0.5, 1.0, 2.0]))
            >>> out.round(3)
            array([0.   , 0.143, 0.5  , 0.857, 1.   ])
        """
        if not self.is_fitted:
            raise ValueError("Normalizer must be fit before transforming")

        # Both are guaranteed non-None after fit(); local vars let the type checker see that.
        assert self.q_low is not None and self.q_high is not None
        q_low: float = self.q_low
        q_high: float = self.q_high

        scores = np.asarray(scores).flatten()

        if abs(q_high - q_low) < 1e-10:
            return np.full_like(scores, 0.5, dtype=float)

        # Extend the range by 20% on each side to allow smoother mapping
        range_extend = (q_high - q_low) * 0.2
        q_low_extended = q_low - range_extend
        q_high_extended = q_high + range_extend

        normalized = (scores - q_low_extended) / (q_high_extended - q_low_extended)

        # Map [q_low_extended, q_high_extended] -> [0, 1], then scale to [0.01, 0.99]
        normalized = 0.01 + normalized * 0.98

        normalized = np.clip(normalized, 0.0, 1.0)

        return normalized
