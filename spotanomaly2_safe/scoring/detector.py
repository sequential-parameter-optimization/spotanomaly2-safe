# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Quantile-based anomaly detection via thresholding."""

from typing import Optional

import numpy as np


class QuantileAnomalyDetector:
    """Anomaly detector using quantile-based thresholding.

    Flags a sample as anomalous when its score exceeds the quantile threshold
    computed from the training distribution.  The threshold is the
    ``high_quantile``-th percentile of the *finite* training scores, so
    approximately ``(1 - high_quantile) * 100 %`` of training samples are
    flagged as anomalies.

    This class is stateful: call :meth:`fit` once on training scores, then
    call :meth:`detect` on any number of test batches.

    Args:
        high_quantile: Quantile used to compute the detection threshold.
            Must be in ``(0, 1)``.  Defaults to ``0.99``, meaning only the
            top 1 % of training scores are flagged.

    Attributes:
        high_quantile: The quantile value passed at construction.
        threshold: The computed threshold after :meth:`fit` is called.
            ``None`` before fitting.

    Examples:
        Basic usage — fit on training scores, then detect on test scores:

        >>> import numpy as np
        >>> from spotanomaly2_safe import QuantileAnomalyDetector
        >>> rng = np.random.default_rng(0)
        >>> train_scores = rng.exponential(scale=1.0, size=500)
        >>> detector = QuantileAnomalyDetector(high_quantile=0.95)
        >>> detector.fit(train_scores)
        >>> test_scores = np.array([0.1, 0.5, 5.0, 0.2, 10.0])
        >>> flags = detector.detect(test_scores)
        >>> flags
        array([0, 0, 1, 0, 1])

        The threshold is available after fitting:

        >>> detector.threshold  # doctest: +SKIP
        2.9957...
    """

    def __init__(self, high_quantile: float = 0.99):
        self.high_quantile = high_quantile
        self.threshold: Optional[float] = None

    def fit(self, scores: np.ndarray) -> None:
        """Compute the quantile threshold from training scores.

        Non-finite values (NaN, ±Inf) are silently ignored.  At least one
        finite score must be present.

        Args:
            scores: 1-D array of training anomaly scores.

        Raises:
            ValueError: If all training scores are non-finite.

        Examples:
            >>> import numpy as np
            >>> from spotanomaly2_safe import QuantileAnomalyDetector
            >>> detector = QuantileAnomalyDetector(high_quantile=0.99)
            >>> detector.fit(np.linspace(0, 1, 200))
            >>> round(detector.threshold, 4)
            0.99
        """
        scores = np.asarray(scores).astype(float, copy=False).ravel()
        scores = scores[np.isfinite(scores)]
        if scores.size == 0:
            raise ValueError(
                "Cannot fit anomaly detector: all training scores are NaN (no finite residuals)."
            )
        self.threshold = float(np.quantile(scores, self.high_quantile))

    def detect(self, scores: np.ndarray) -> np.ndarray:
        """Flag samples as anomalous when their score exceeds the threshold.

        Args:
            scores: Array of anomaly scores to evaluate.

        Returns:
            Integer array of the same length as ``scores``.  Values are
            ``1`` (anomaly) or ``0`` (normal).

        Raises:
            ValueError: If :meth:`fit` has not been called yet.

        Examples:
            >>> import numpy as np
            >>> from spotanomaly2_safe import QuantileAnomalyDetector
            >>> detector = QuantileAnomalyDetector(high_quantile=0.9)
            >>> detector.fit(np.arange(100, dtype=float))
            >>> detector.detect(np.array([0.0, 50.0, 95.0, 100.0]))
            array([0, 0, 1, 1])
        """
        if self.threshold is None:
            raise ValueError("Detector must be fit before detecting")

        flags = (scores > self.threshold).astype(int)
        return flags
