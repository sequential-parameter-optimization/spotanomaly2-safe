# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exception hierarchy for the anomaly scoring library."""


class SpotAnomalySafeError(Exception):
    """Base exception for all ``spotanomaly2_safe`` errors.

    Catch this to handle any library-specific error in a single ``except``
    clause.

    Examples:
        >>> from spotanomaly2_safe.exceptions import SpotAnomalySafeError
        >>> try:
        ...     raise SpotAnomalySafeError("something went wrong")
        ... except SpotAnomalySafeError as e:
        ...     print(e)
        something went wrong
    """

    pass


class InsufficientDataException(SpotAnomalySafeError, ValueError):
    """Raised when there is not enough data for scoring or detection.

    Inherits from both :class:`SpotAnomalySafeError` and :class:`ValueError`
    so callers can catch it either way.

    The library requires at least :data:`~spotanomaly2_safe.constants.MIN_TRAIN_SIZE`
    samples (default 100) to produce reliable anomaly scores.

    Examples:
        >>> from spotanomaly2_safe.exceptions import InsufficientDataException
        >>> try:
        ...     raise InsufficientDataException("need at least 100 samples, got 12")
        ... except ValueError as e:
        ...     print(e)
        need at least 100 samples, got 12
    """

    pass
