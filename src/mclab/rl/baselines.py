"""Baseline policies: hold, TWAP, Almgren-Chriss and myopic one-step Monte Carlo.

TWAP and Almgren-Chriss trade from the start inventory to a target (the flat-mode
target, else 0) by the close; they are execution schedules, not advisors, and are
included as the classical references.
"""

from __future__ import annotations

import numpy as np

from mclab.mc.rng import generator
from mclab.rl.env import Spec, State, action_grid
from mclab.rl.fqi import _immediate
from mclab.rl.market import Day, innovations


def hold(st: State, spec: Spec, day: Day) -> np.ndarray:
    return np.zeros_like(st.q)


def _target(spec: Spec) -> int:
    return spec.target if spec.mode == "flat" else 0


def twap(st: State, spec: Spec, day: Day) -> np.ndarray:
    """Equal slices of the remaining distance to the target."""
    left = day.n - st.t
    return np.rint((_target(spec) - st.q) / left).astype(np.int64)


def ac_trajectory(spec: Spec, day: Day) -> np.ndarray:
    """Discrete Almgren-Chriss holdings ``x_0..x_n`` (linear temporary impact, no permanent impact).

    Temporary impact per share is ``S0 * eta * u / V`` (plus the half-spread, a
    constant per share that does not change the schedule). With ``kappa`` from
    ``cosh(kappa) = 1 + lam * S0^2 * var / (2 * eta_tilde)``, the holdings are
    ``x_k = target + (q0 - target) sinh(kappa (n - k)) / sinh(kappa n)``.
    """
    n, S0 = day.n, day.S0
    var = float(day.var.mean())
    eta_t = S0 * spec.costs.eta / float(day.volume.mean())
    tgt = _target(spec)
    k = np.arange(n + 1)
    if eta_t <= 0 or spec.lam <= 0:
        return tgt + (spec.q0 - tgt) * (n - k) / n
    arg = 1.0 + spec.lam * S0**2 * var / (2.0 * eta_t)
    kap = float(np.arccosh(arg))
    if kap * n > 700:  # immediate liquidation in the limit
        return np.where(k == 0, spec.q0, tgt).astype(float)
    return tgt + (spec.q0 - tgt) * np.sinh(kap * (n - k)) / np.sinh(kap * n)


def almgren_chriss(spec: Spec, day: Day):
    traj = ac_trajectory(spec, day)

    def pol(st: State, sp: Spec, d: Day) -> np.ndarray:
        return np.rint(traj[st.t + 1] - st.q).astype(np.int64)
    return pol


def myopic_mc(n_paths: int = 256, seed: int = 0):
    """Trade if the one-interval expected gain, estimated by Monte Carlo, beats holding.

    The gain of action ``u`` is ``q' (S' - S) - cost(u) - risk(q')`` averaged over
    the same ``n_paths`` innovations for every action (common random numbers).
    """
    rng = generator(seed)

    def pol(st: State, spec: Spec, day: Day) -> np.ndarray:
        actions = action_grid(spec)
        imm, qn, bn, ok = _immediate(spec, day, st.t, st.S, st.q, st.b, actions)
        eps = innovations(rng.standard_normal(n_paths), day.nu)
        dS = day.mu[st.t] + np.sqrt(day.var[st.t]) * eps  # simple returns
        mc_gain = qn * st.S[:, None] * dS.mean()  # MC estimate of the expected price move
        exp_part = qn * st.S[:, None] * day.mu[st.t]
        val = np.where(ok, imm - exp_part + mc_gain, -np.inf)
        best = np.argmax(val >= val.max(axis=1, keepdims=True) - 1e-12, axis=1)
        return actions[best]
    return pol
