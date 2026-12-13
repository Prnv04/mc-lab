"""Payoffs on simulated paths ``S`` of shape ``(n_paths, n_steps + 1)`` (column 0 = S0).

Each function returns undiscounted payoffs of shape ``(n_paths,)``.
"""

from __future__ import annotations

import numpy as np


def call(S: np.ndarray, K: float) -> np.ndarray:
    return np.maximum(S[:, -1] - K, 0.0)


def put(S: np.ndarray, K: float) -> np.ndarray:
    return np.maximum(K - S[:, -1], 0.0)


def digital_call(S: np.ndarray, K: float, cash: float = 1.0) -> np.ndarray:
    return cash * (S[:, -1] > K)


def asian_arithmetic_call(S: np.ndarray, K: float) -> np.ndarray:
    """Average over the monitoring dates ``t_1..t_m`` (S0 excluded)."""
    return np.maximum(S[:, 1:].mean(axis=1) - K, 0.0)


def asian_geometric_call(S: np.ndarray, K: float) -> np.ndarray:
    return np.maximum(np.exp(np.log(S[:, 1:]).mean(axis=1)) - K, 0.0)


def down_and_out_call(S: np.ndarray, K: float, H: float) -> np.ndarray:
    """Discretely monitored at ``t_1..t_m``; knocked out if any ``S_{t_i} <= H``."""
    alive = S[:, 1:].min(axis=1) > H
    return alive * np.maximum(S[:, -1] - K, 0.0)


def tail_indicator(S: np.ndarray, level: float) -> np.ndarray:
    """``1[S_T < level]`` for tail probabilities."""
    return (S[:, -1] < level).astype(float)
