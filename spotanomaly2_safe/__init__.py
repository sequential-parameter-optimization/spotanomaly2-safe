# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stateless anomaly scoring library for forecast-based anomaly detection."""

__version__ = "0.1.0"

from spotanomaly2_safe.exceptions import InsufficientDataException, SpotAnomalySafeError
from spotanomaly2_safe.scoring.detector import QuantileAnomalyDetector
from spotanomaly2_safe.scoring.normalizer import ScoreNormalizer
from spotanomaly2_safe.scoring.pipeline import ForecastingAnomalyDetector
from spotanomaly2_safe.scoring.scorers import (
    IsolationForestAnomalyScorer,
    KMeansAnomalyScorer,
    NormAnomalyScorer,
)

__all__ = [
    "ForecastingAnomalyDetector",
    "IsolationForestAnomalyScorer",
    "InsufficientDataException",
    "KMeansAnomalyScorer",
    "NormAnomalyScorer",
    "QuantileAnomalyDetector",
    "ScoreNormalizer",
    "SpotAnomalySafeError",
]
