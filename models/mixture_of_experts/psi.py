from typing import Tuple
import numpy as np


def bin_edges_uniform(values: np.ndarray, bins: int) -> np.ndarray:
    lo, hi = np.nanmin(values), np.nanmax(values)
    if lo == hi:
        hi = lo + 1e-9
    return np.linspace(lo, hi, bins + 1)


def bin_edges_quantile(values: np.ndarray, bins: int) -> np.ndarray:
    qs = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.nanquantile(values, qs))
    if len(edges) < 2:
        edges = bin_edges_uniform(values, bins)
    return edges


def psi_between(a: np.ndarray, b: np.ndarray, method: str = "uniform", bins: int = 10) -> Tuple[float, np.ndarray]:
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if method not in {"uniform", "quantile"}:
        method = "uniform"
    if method == "uniform":
        edges = bin_edges_uniform(np.concatenate([a, b]), bins)
    else:
        edges = bin_edges_quantile(np.concatenate([a, b]), bins)
    ah, _ = np.histogram(a, bins=edges)
    bh, _ = np.histogram(b, bins=edges)
    ap = ah / max(1, ah.sum()); bp = bh / max(1, bh.sum())
    ap = np.clip(ap, 1e-9, None); bp = np.clip(bp, 1e-9, None)
    psi = ((ap - bp) * np.log(ap / bp)).sum()
    return float(psi), edges
