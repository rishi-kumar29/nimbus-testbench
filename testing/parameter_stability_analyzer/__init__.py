"""
Nimbus Parameter Stability Analyzer Package
===========================================

This package provides tools for model stability, drift detection,
and coefficient evolution tracking across rolling windows.

Modules:
--------
- rolling_window: Defines RollingWindowTrainer for window-based model retraining.
- coefficient_tracker: Tracks and visualizes coefficient changes over time.
- distribution_drift: Computes PSI, CSI, and JSD for feature drift.
- cusum_test: Performs CUSUM residual tests for structural model breaks.
- reporting: Combines all analyses into a unified stability report.
"""

# Core classes and utilities
from .rolling_window import RollingWindowTrainer
from .coefficient_tracking import CoefficientTracker
from .distribution_drift import DistributionDriftAnalyzer
from .cusum_test import CUSUMTestAnalyzer
from .reporting import StabilityReport, generate_full_report

__all__ = [
    "RollingWindowTrainer",
    "CoefficientTracker",
    "DistributionDriftAnalyzer",
    "CUSUMTestAnalyzer",
    "StabilityReport",
    "generate_full_report"
]

__version__ = "0.1.0"
