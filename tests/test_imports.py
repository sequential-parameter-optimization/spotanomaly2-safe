# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Verify all public classes can be imported."""


def test_import_from_package():
    from spotanomaly2_safe import (
        ForecastingAnomalyDetector,
        IsolationForestAnomalyScorer,
        KMeansAnomalyScorer,
        NormAnomalyScorer,
        QuantileAnomalyDetector,
        ScoreNormalizer,
    )

    assert ForecastingAnomalyDetector is not None
    assert IsolationForestAnomalyScorer is not None
    assert KMeansAnomalyScorer is not None
    assert NormAnomalyScorer is not None
    assert QuantileAnomalyDetector is not None
    assert ScoreNormalizer is not None


def test_import_from_scoring_submodules():
    from spotanomaly2_safe.scoring.scorers import (
        IsolationForestAnomalyScorer,
        KMeansAnomalyScorer,
        NormAnomalyScorer,
    )
    from spotanomaly2_safe.scoring.normalizer import ScoreNormalizer
    from spotanomaly2_safe.scoring.detector import QuantileAnomalyDetector
    from spotanomaly2_safe.scoring.pipeline import ForecastingAnomalyDetector

    assert ForecastingAnomalyDetector is not None
    assert IsolationForestAnomalyScorer is not None
    assert KMeansAnomalyScorer is not None
    assert NormAnomalyScorer is not None
    assert QuantileAnomalyDetector is not None
    assert ScoreNormalizer is not None


def test_import_constants():
    from spotanomaly2_safe.constants import MIN_TRAIN_SIZE, TRAIN_TEST_SPLIT_RATIO

    assert MIN_TRAIN_SIZE == 100
    assert TRAIN_TEST_SPLIT_RATIO == 0.6


def test_import_exceptions():
    from spotanomaly2_safe.exceptions import (
        InsufficientDataException,
        SpotAnomalySafeError,
    )

    assert issubclass(InsufficientDataException, SpotAnomalySafeError)
    assert issubclass(InsufficientDataException, ValueError)


def test_version():
    import spotanomaly2_safe

    assert spotanomaly2_safe.__version__ == "0.1.0"
