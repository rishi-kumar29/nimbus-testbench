"""
Time Series Robustness Testing Framework

A comprehensive framework for testing the robustness of time series forecasting models
under various conditions including missing data and temporal cross-validation.
"""

from .models import (
    TimeSeriesModelWrapper,
    ARIMAWrapper,
    ARIMAXWrapper,
    SARIMAWrapper,
    ExponentialSmoothingWrapper,
    LSTMWrapper,
    ProphetWrapper,  # may be None if prophet not installed
    OLSTimeSeriesWrapper
)

from .testing import TimeSeriesRobustnessTester

__version__ = "0.1.0"
__all__ = [
    "TimeSeriesModelWrapper",
    "ARIMAWrapper",
    "ARIMAXWrapper",
    "SARIMAWrapper",
    "ExponentialSmoothingWrapper",
    "LSTMWrapper",
    "OLSTimeSeriesWrapper",
    "TimeSeriesRobustnessTester"
]
if ProphetWrapper is not None:  # type: ignore[name-defined]
    __all__.append("ProphetWrapper")
