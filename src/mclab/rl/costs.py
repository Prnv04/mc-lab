"""Transaction costs and the budget arithmetic of the advisor.

A trade of ``u`` shares (``u > 0`` buy, ``u < 0`` sell) at mid price ``S`` in an
interval with expected volume ``V`` executes at

    S * (1 + sign(u) * (half_spread + eta * |u| / V))   plus ``fee`` per share,

so its cost beyond the mid is ``|u| * (S * (half_spread + eta * |u| / V) + fee)``.
A buy spends ``u * S + cost``; that amount is what counts against the budget.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    """Half-spread and impact as fractions of the price, fee in USD per share."""

    half_spread: float = 2e-4
    eta: float = 0.1
    fee: float = 0.0

    def cost(self, u: np.ndarray, S: np.ndarray, V: float) -> np.ndarray:
        """Cost beyond the mid price in USD (always >= 0)."""
        a = np.abs(u)
        return a * (S * (self.half_spread + self.eta * a / V) + self.fee)

    def spend(self, u: np.ndarray, S: np.ndarray, V: float) -> np.ndarray:
        """Cash paid for a buy (0 for a sale or a hold)."""
        ub = np.maximum(u, 0)
        return ub * S + self.cost(ub, S, V)

    def proceeds(self, u: np.ndarray, S: np.ndarray, V: float) -> np.ndarray:
        """Cash received for a sale (0 for a buy or a hold)."""
        us = np.maximum(-u, 0)
        return us * S - self.cost(us, S, V)

    def max_buy(self, b: np.ndarray, S: np.ndarray, V: float) -> np.ndarray:
        """Largest integer number of shares whose spend is at most the budget ``b``."""
        b = np.maximum(np.asarray(b, dtype=float), 0.0)
        S = np.asarray(S, dtype=float)
        lin = S * (1.0 + self.half_spread) + self.fee
        quad = S * self.eta / V
        with np.errstate(divide="ignore", invalid="ignore"):
            root = np.where(quad > 0, (-lin + np.sqrt(lin * lin + 4.0 * quad * b)) / (2.0 * quad), b / lin)
        u = np.floor(root + 1e-9).astype(np.int64)
        # rounding guard: never return an amount that does not fit
        for _ in range(2):
            u = np.where((u > 0) & (self.spend(u, S, V) > b), u - 1, u)
        return np.maximum(u, 0)
