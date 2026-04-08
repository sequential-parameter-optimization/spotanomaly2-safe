# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""End-to-end anomaly detection pipeline combining scorer, normalizer, and detector."""

from typing import Any, Optional

import pandas as pd

from spotanomaly2_safe.scoring.detector import QuantileAnomalyDetector
from spotanomaly2_safe.scoring.normalizer import ScoreNormalizer
from spotanomaly2_safe.scoring.scorers import (
    IsolationForestAnomalyScorer,
    KMeansAnomalyScorer,
    NormAnomalyScorer,
)


class ForecastingAnomalyDetector:
    """End-to-end anomaly detection pipeline for forecasting models.

    Orchestrates three components in sequence:

    1. **Scorer** — computes a raw anomaly score from the residuals
       ``y_true - y_pred``.  Choose from ``"KMeansScorer"``,
       ``"IsolationForestScorer"``, or ``"NormScorer"``.
    2. **Normalizer** (optional) — maps raw scores to ``[0, 1]`` using
       :class:`~spotanomaly2_safe.scoring.normalizer.ScoreNormalizer`.
    3. **Detector** — flags samples whose score exceeds the
       ``high_quantile``-th percentile of training scores using
       :class:`~spotanomaly2_safe.scoring.detector.QuantileAnomalyDetector`.

    The pipeline is designed for safety-critical environments:

    * **Deterministic** — identical inputs always produce identical outputs.
    * **Fail-safe** — raises explicit exceptions rather than silently
      producing wrong results.
    * **Stateless externally** — no file I/O, no network access, no global
      mutable state.

    Args:
        scorer_name: Name of the scoring algorithm.  One of
            ``"KMeansScorer"``, ``"IsolationForestScorer"``,
            ``"NormScorer"``.
        scorer_params: Keyword arguments forwarded to the scorer constructor.
            Parameters not accepted by the selected scorer are silently
            ignored.
        high_quantile: Quantile threshold for the anomaly detector.
            Defaults to ``0.99``.  When ``scorer_name="IsolationForestScorer"``
            and this value is the default ``0.99``, it is automatically
            raised to ``0.995`` to account for the wider score distribution.
        normalize_scores: Whether to include a normalized score column
            (``anomaly_score_normalized``) in the output.
        normalization_quantile: Quantile used by the
            :class:`~spotanomaly2_safe.scoring.normalizer.ScoreNormalizer`.

    Examples:
        **Quickstart** — one-call fit-and-detect:

        >>> import numpy as np
        >>> import pandas as pd
        >>> from spotanomaly2_safe import ForecastingAnomalyDetector
        >>> rng = np.random.default_rng(0)
        >>> idx_train = pd.RangeIndex(300)
        >>> idx_test  = pd.RangeIndex(300, 350)
        >>> y_true_train = pd.DataFrame(rng.normal(size=(300, 1)), index=idx_train)
        >>> y_pred_train = pd.DataFrame(rng.normal(scale=0.1, size=(300, 1)) + y_true_train.values, index=idx_train)
        >>> y_true_test  = pd.DataFrame(rng.normal(size=(50, 1)),  index=idx_test)
        >>> y_pred_test  = pd.DataFrame(rng.normal(scale=0.1, size=(50, 1)) + y_true_test.values, index=idx_test)
        >>> det = ForecastingAnomalyDetector(scorer_name="KMeansScorer")
        >>> scores_df, flags_df = det.fit_score_detect(
        ...     y_true_train, y_pred_train,
        ...     y_true_test,  y_pred_test,
        ... )
        >>> list(scores_df.columns)
        ['anomaly_score', 'anomaly_score_normalized']
        >>> list(flags_df.columns)
        ['anomaly_flag']

        **Inject a clear outlier and verify it is flagged**:

        >>> y_true_test_spike = y_true_test.copy()
        >>> y_pred_test_spike = y_pred_test.copy()
        >>> y_true_test_spike.iloc[0, 0] = 1000.0   # large residual
        >>> scores_df2, flags_df2 = det.score_and_detect(y_true_test_spike, y_pred_test_spike)
        >>> int(flags_df2["anomaly_flag"].iloc[0])
        1

        **Using IsolationForest with custom parameters**:

        >>> det_if = ForecastingAnomalyDetector(
        ...     scorer_name="IsolationForestScorer",
        ...     scorer_params={"n_estimators": 200, "contamination": 0.05},
        ... )
        >>> scores_df3, flags_df3 = det_if.fit_score_detect(
        ...     y_true_train, y_pred_train,
        ...     y_true_test,  y_pred_test,
        ... )
        >>> "anomaly_flag" in flags_df3.columns
        True
    """

    def __init__(
        self,
        scorer_name: str = "KMeansScorer",
        scorer_params: Optional[dict[str, Any]] = None,
        high_quantile: float = 0.99,
        normalize_scores: bool = True,
        normalization_quantile: float = 0.99,
    ):
        self.scorer_name = scorer_name
        self.scorer_params = scorer_params or {}

        # IsolationForest scores have a different distribution, so use a higher quantile
        # to avoid flagging too many anomalies. Default to 0.995 if using default 0.99.
        if scorer_name == "IsolationForestScorer" and high_quantile == 0.99:
            effective_quantile = 0.995
        else:
            effective_quantile = high_quantile

        self.high_quantile = effective_quantile
        self.normalize_scores = normalize_scores
        self.normalization_quantile = normalization_quantile

        filtered_params = self._filter_scorer_params(scorer_name, self.scorer_params)

        if scorer_name == "KMeansScorer":
            self.scorer = KMeansAnomalyScorer(**filtered_params)
        elif scorer_name == "NormScorer":
            self.scorer = NormAnomalyScorer(**filtered_params)
        elif scorer_name == "IsolationForestScorer":
            self.scorer = IsolationForestAnomalyScorer(**filtered_params)
        else:
            raise ValueError(f"Unknown scorer: {scorer_name}")

        self.detector = QuantileAnomalyDetector(high_quantile=effective_quantile)

        self.normalizer: Optional[ScoreNormalizer] = None
        if self.normalize_scores:
            self.normalizer = ScoreNormalizer(
                normalization_quantile=self.normalization_quantile
            )

    def _filter_scorer_params(
        self, scorer_name: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        """Filter scorer parameters to only include valid ones for the selected scorer.

        Args:
            scorer_name: Name of the scorer.
            params: Dictionary of candidate parameters.

        Returns:
            Dictionary containing only the keys accepted by the chosen scorer.
        """
        valid_params = {
            "KMeansScorer": {
                "n_clusters",
                "window",
                "component_wise",
                "auto_select_k",
                "k_min",
                "k_max",
            },
            "NormScorer": {"ord"},
            "IsolationForestScorer": {
                "contamination",
                "n_estimators",
                "max_samples",
                "random_state",
                "window",
                "component_wise",
            },
        }

        if scorer_name not in valid_params:
            return params

        valid_keys = valid_params[scorer_name]
        filtered = {k: v for k, v in params.items() if k in valid_keys}

        return filtered

    def fit(self, y_true_train: pd.DataFrame, y_pred_train: pd.DataFrame) -> None:
        """Fit the pipeline on training data.

        Computes residuals ``y_true_train - y_pred_train``, then:

        1. Fits the scorer on the training residuals.
        2. Scores the training residuals to obtain training anomaly scores.
        3. Fits the normalizer (if enabled) on the training scores.
        4. Fits the detector on the training scores to compute the threshold.

        Args:
            y_true_train: DataFrame of ground-truth values for the training
                period.  Shape ``(n_train, n_features)``.
            y_pred_train: DataFrame of forecast values for the training
                period.  Must have the same shape as ``y_true_train``.

        Examples:
            >>> import numpy as np
            >>> import pandas as pd
            >>> from spotanomaly2_safe import ForecastingAnomalyDetector
            >>> rng = np.random.default_rng(1)
            >>> y_true = pd.DataFrame(rng.normal(size=(200, 2)))
            >>> y_pred = pd.DataFrame(y_true.values + rng.normal(scale=0.2, size=(200, 2)))
            >>> det = ForecastingAnomalyDetector(scorer_name="NormScorer")
            >>> det.fit(y_true, y_pred)
            >>> det.detector.threshold is not None
            True
        """
        residuals_train = y_true_train.values - y_pred_train.values

        self.scorer.fit(residuals_train)

        train_scores = self.scorer.score(residuals_train)

        if self.normalizer is not None:
            self.normalizer.fit(train_scores)

        self.detector.fit(train_scores)

    def score_and_detect(
        self, y_true_test: pd.DataFrame, y_pred_test: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Score and detect anomalies on test data.

        Requires the pipeline to have been fitted first via :meth:`fit`.

        Args:
            y_true_test: DataFrame of ground-truth values for the test period.
            y_pred_test: DataFrame of forecast values for the test period.
                Must have the same shape as ``y_true_test``.

        Returns:
            A tuple ``(scores_df, flags_df)`` where:

            * ``scores_df`` — DataFrame indexed like ``y_true_test`` with
              columns:

              - ``"anomaly_score"`` — raw scorer output (higher = more
                anomalous).
              - ``"anomaly_score_normalized"`` — score mapped to ``[0, 1]``
                (only present when ``normalize_scores=True``).

            * ``flags_df`` — DataFrame indexed like ``y_true_test`` with a
              single column ``"anomaly_flag"`` containing ``0`` (normal) or
              ``1`` (anomaly).

        Examples:
            >>> import numpy as np
            >>> import pandas as pd
            >>> from spotanomaly2_safe import ForecastingAnomalyDetector
            >>> rng = np.random.default_rng(2)
            >>> y_tr  = pd.DataFrame(rng.normal(size=(200, 1)))
            >>> yp_tr = pd.DataFrame(y_tr.values + rng.normal(scale=0.1, size=(200, 1)))
            >>> y_te  = pd.DataFrame(rng.normal(size=(20, 1)), index=pd.RangeIndex(200, 220))
            >>> yp_te = pd.DataFrame(y_te.values + rng.normal(scale=0.1, size=(20, 1)), index=pd.RangeIndex(200, 220))
            >>> det = ForecastingAnomalyDetector(scorer_name="NormScorer", normalize_scores=False)
            >>> det.fit(y_tr, yp_tr)
            >>> scores_df, flags_df = det.score_and_detect(y_te, yp_te)
            >>> scores_df.index.equals(y_te.index)
            True
        """
        residuals_test = y_true_test.values - y_pred_test.values

        test_scores = self.scorer.score(residuals_test)

        test_flags = self.detector.detect(test_scores)

        scores_df = pd.DataFrame(
            test_scores, index=y_true_test.index, columns=["anomaly_score"]
        )

        if self.normalizer is not None:
            temp_normalizer = ScoreNormalizer(
                normalization_quantile=self.normalization_quantile
            )
            temp_normalizer.fit(test_scores)
            normalized_scores = temp_normalizer.transform(test_scores)
            scores_df["anomaly_score_normalized"] = normalized_scores

        flags_df = pd.DataFrame(
            test_flags, index=y_true_test.index, columns=["anomaly_flag"]
        )

        return scores_df, flags_df

    def fit_score_detect(
        self,
        y_true_train: pd.DataFrame,
        y_pred_train: pd.DataFrame,
        y_true_test: pd.DataFrame,
        y_pred_test: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fit on training data and score/detect on test data in one call.

        Convenience wrapper that calls :meth:`fit` followed by
        :meth:`score_and_detect`.  Use this when training and test data are
        available at the same time.

        Args:
            y_true_train: Ground-truth values for the training period.
            y_pred_train: Forecast values for the training period.
            y_true_test: Ground-truth values for the test period.
            y_pred_test: Forecast values for the test period.

        Returns:
            Same ``(scores_df, flags_df)`` tuple as :meth:`score_and_detect`.

        Examples:
            >>> import numpy as np
            >>> import pandas as pd
            >>> from spotanomaly2_safe import ForecastingAnomalyDetector
            >>> rng = np.random.default_rng(3)
            >>> n_train, n_test = 300, 50
            >>> idx_tr = pd.RangeIndex(n_train)
            >>> idx_te = pd.RangeIndex(n_train, n_train + n_test)
            >>> y_tr  = pd.DataFrame(rng.normal(size=(n_train, 2)), index=idx_tr)
            >>> yp_tr = pd.DataFrame(y_tr.values + rng.normal(scale=0.1, size=(n_train, 2)), index=idx_tr)
            >>> y_te  = pd.DataFrame(rng.normal(size=(n_test, 2)), index=idx_te)
            >>> yp_te = pd.DataFrame(y_te.values + rng.normal(scale=0.1, size=(n_test, 2)), index=idx_te)
            >>> det = ForecastingAnomalyDetector(
            ...     scorer_name="KMeansScorer",
            ...     scorer_params={"n_clusters": 3},
            ... )
            >>> scores_df, flags_df = det.fit_score_detect(y_tr, yp_tr, y_te, yp_te)
            >>> scores_df.shape[0] == n_test
            True
        """
        self.fit(y_true_train, y_pred_train)
        return self.score_and_detect(y_true_test, y_pred_test)
