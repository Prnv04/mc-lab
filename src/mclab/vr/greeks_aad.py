"""Adjoint algorithmic differentiation (AAD) of Monte Carlo prices with ``torch``.

The GBM path generator and the payoff are written in torch; one backward pass
gives the pathwise delta and vega together (all first-order sensitivities for
the cost of about one extra valuation, independent of how many parameters).
Error bars come from ``SUB_BATCHES`` independent sub-batches. Like any
pathwise method, AAD is not valid for discontinuous payoffs (digitals,
barriers) unless they are smoothed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mclab.mc import rng
from mclab.vr.core import SUB_BATCHES, split_seeds


def _payoff_torch(problem: Any, S: Any, torch: Any) -> Any:
    K = problem.K
    if problem.kind == "call":
        return torch.clamp(S[:, -1] - K, min=0.0)
    if problem.kind == "put":
        return torch.clamp(K - S[:, -1], min=0.0)
    if problem.kind == "asian_arith":
        return torch.clamp(S.mean(dim=1) - K, min=0.0)
    if problem.kind == "asian_geo":
        return torch.clamp(torch.exp(torch.log(S).mean(dim=1)) - K, min=0.0)
    raise ValueError(f"AAD (pathwise) not valid for {problem.kind}")


def aad_on_normals(problem: Any, Z: np.ndarray) -> tuple[float, float, float]:
    """Price, delta and vega for one block of normals ``Z`` (one reverse pass)."""
    import torch

    dt_t = torch.tensor(np.diff(np.concatenate([[0.0], problem.times])), dtype=torch.float64)
    t_t = torch.tensor(problem.times, dtype=torch.float64)
    Zt = torch.from_numpy(np.ascontiguousarray(Z, dtype=np.float64))
    S0 = torch.tensor(problem.S0, dtype=torch.float64, requires_grad=True)
    sig = torch.tensor(problem.sigma, dtype=torch.float64, requires_grad=True)
    W = torch.cumsum(Zt * torch.sqrt(dt_t), dim=1)
    S = S0 * torch.exp((problem.r - problem.q - 0.5 * sig**2) * t_t + sig * W)
    price = np.exp(-problem.r * problem.T) * _payoff_torch(problem, S, torch).mean()
    d_s0, d_sig = torch.autograd.grad(price, [S0, sig])
    return price.item(), d_s0.item(), d_sig.item()


def aad_greeks(problem: Any, n_paths: int, seed: int) -> dict[str, np.ndarray]:
    """Sub-batch estimates of price, delta and vega from reverse-mode autodiff."""
    per = max(n_paths // SUB_BATCHES, 2)
    rows = [aad_on_normals(problem, rng.pseudo_normals(per, problem.dims, s))
            for s in split_seeds(seed, SUB_BATCHES)]
    arr = np.array(rows)
    return {"price": arr[:, 0], "delta": arr[:, 1], "vega": arr[:, 2]}


def aad(problem: Any, n_paths: int, seed: int, greek: str = "delta") -> np.ndarray:
    """Common-signature adapter: sub-batch estimates of one Greek (units)."""
    return aad_greeks(problem, n_paths, seed)[greek]
