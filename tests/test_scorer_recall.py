# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Detection-recall regression tests for the scoring pipeline.

These tests measure how many *injected* anomalies each scorer catches on a
canonical synthetic fixture, as opposed to the shape/contract checks in
``test_scorers.py`` and the smoke checks in ``test_integration.py``.

The headline finding (2026-05) is that ``IsolationForestScorer`` recalls
only ~65 % of obvious 4-sigma residual spikes while ``KMeansScorer`` and
``NormScorer`` recall 100 % on the same fixture.  The aspirational test
for IF is therefore marked ``xfail``; a separate floor test guards
against further regression.
"""

import numpy as np
import pandas as pd
import pytest

from spotanomaly2_safe.scoring.pipeline import ForecastingAnomalyDetector


def _make_injected_anomaly_fixture(
    n_train: int = 500,
    n_test: int = 200,
    n_cols: int = 3,
    n_anomalies: int = 20,
    anomaly_magnitude: float = 4.0,
    seed: int = 42,
):
    """Build (true_train, pred_train, true_test, pred_test, anom_idx).

    Training residuals are small Gaussian noise.  ``n_anomalies`` rows in
    the test set have one column's prediction shifted by
    ``anomaly_magnitude`` (large compared to the residual scale of ~0.1),
    producing obvious outliers.  ``anom_idx`` is the sorted positional
    index of the injected rows within the test set.
    """
    rng = np.random.default_rng(seed)
    idx_train = pd.date_range("2025-01-01", periods=n_train, freq="5min")
    idx_test = pd.date_range(
        idx_train[-1] + pd.Timedelta("5min"), periods=n_test, freq="5min"
    )
    cols = [f"sensor_{i}" for i in range(n_cols)]

    true_train = pd.DataFrame(
        rng.standard_normal((n_train, n_cols)), index=idx_train, columns=cols
    )
    pred_train = true_train + rng.normal(0, 0.1, (n_train, n_cols))

    true_test = pd.DataFrame(
        rng.standard_normal((n_test, n_cols)), index=idx_test, columns=cols
    )
    pred_test = true_test + rng.normal(0, 0.1, (n_test, n_cols))

    anom_idx = np.sort(rng.choice(n_test, size=n_anomalies, replace=False))
    for i in anom_idx:
        col = int(rng.integers(0, n_cols))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        pred_test.iat[int(i), col] = (
            pred_test.iat[int(i), col] + sign * anomaly_magnitude
        )

    return true_train, pred_train, true_test, pred_test, anom_idx


def _recall_precision(scorer_name: str, fixture, high_quantile: float = 0.95):
    true_train, pred_train, true_test, pred_test, anom_idx = fixture
    detector = ForecastingAnomalyDetector(
        scorer_name=scorer_name,
        scorer_params={"n_clusters": 3},
        high_quantile=high_quantile,
        normalize_scores=False,
    )
    _, flags = detector.fit_score_detect(true_train, pred_train, true_test, pred_test)
    flagged = set(np.flatnonzero(flags["anomaly_flag"].values).tolist())
    truth = set(int(i) for i in anom_idx)
    tp = len(flagged & truth)
    recall = tp / len(truth)
    precision = tp / max(len(flagged), 1)
    return recall, precision


@pytest.fixture(scope="module")
def injected_anomaly_fixture():
    """Canonical 500-train / 200-test / 20-anomaly fixture, seed=42."""
    return _make_injected_anomaly_fixture()


class TestRecallOnInjectedAnomalies:
    """Detection recall on a canonical 20-anomaly fixture."""

    @pytest.mark.parametrize("scorer_name", ["KMeansScorer", "NormScorer"])
    def test_strong_scorers_achieve_perfect_recall(
        self, scorer_name, injected_anomaly_fixture
    ):
        """KMeans and Norm catch every injected 4-sigma residual spike."""
        recall, _ = _recall_precision(scorer_name, injected_anomaly_fixture)
        assert recall == 1.0, (
            f"{scorer_name} recall regressed to {recall:.3f}; expected 1.0"
        )

    @pytest.mark.xfail(
        reason=(
            "IsolationForestScorer under-detects residual anomalies on this "
            "fixture: observed recall ~0.65 vs 1.00 for KMeans/Norm. "
            "Remove the xfail once IF tuning closes the gap."
        ),
        strict=True,
    )
    def test_isolation_forest_should_match_strong_scorers(
        self, injected_anomaly_fixture
    ):
        """Aspirational target for IF: recall on par with KMeans / Norm."""
        recall, _ = _recall_precision("IsolationForestScorer", injected_anomaly_fixture)
        assert recall >= 0.95, f"IsolationForest recall {recall:.3f} below 0.95 target"

    def test_isolation_forest_recall_floor(self, injected_anomaly_fixture):
        """Guard against *further* regression in IF detection recall.

        Empirically observed recall on the canonical fixture is ~0.65.
        The 0.50 floor exists to detect accidental degradation; it is
        deliberately well below the observed value.  Adjust upwards
        whenever IF improves so this floor tracks reality.
        """
        recall, _ = _recall_precision("IsolationForestScorer", injected_anomaly_fixture)
        assert recall >= 0.50, (
            f"IsolationForest recall {recall:.3f} fell below the regression "
            "floor of 0.50; investigate before merging."
        )

    def test_isolation_forest_underperforms_strong_scorers(
        self, injected_anomaly_fixture
    ):
        """Document the gap explicitly: IF currently recalls less than KMeans.

        This test will *fail* once IF closes the gap, at which point it
        should be deleted along with the xfail above.  Keeping the gap
        encoded in the test suite makes the regression visible in CI.
        """
        if_recall, _ = _recall_precision(
            "IsolationForestScorer", injected_anomaly_fixture
        )
        km_recall, _ = _recall_precision("KMeansScorer", injected_anomaly_fixture)
        assert if_recall < km_recall, (
            f"IsolationForest no longer underperforms KMeans "
            f"(IF={if_recall:.3f}, KMeans={km_recall:.3f}) — remove this test "
            "and the xfail above; the IF gap has closed."
        )
