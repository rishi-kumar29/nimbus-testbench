from typing import Optional, Sequence
import numpy as np
import pandas as pd


def ensure_1d(arr) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 2 and a.shape[1] == 1:
        a = a.ravel()
    return a


def is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def has_attr(obj, names: Sequence[str]) -> Optional[str]:
    for n in names:
        if hasattr(obj, n):
            return n
    return None
