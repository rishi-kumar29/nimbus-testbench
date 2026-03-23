"""
nimbus.testing.performance.error_slicing
A small diagnostics library for segment-level error slicing.
"""
from .dataset import Dataset
from .test_suite import TestSuite
from .diagnose_result import DiagnoseResult
from .utils import safe_div


__all__ = [
    "Dataset",
    "TestSuite",
    "safe_div"
]
