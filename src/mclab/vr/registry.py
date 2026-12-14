"""The variance-reduction methods of E1, by name: ``name -> (function, options, applicable problems or None)``."""

from __future__ import annotations

from mclab.vr import (
    basic,
    conditional,
    control_variates,
    hermite_cv,
    importance,
    moment_matching,
    qmc,
)
from mclab.vr import stratified as st
from mclab.vr.mlmc import as_method

METHODS: dict[str, tuple] = {
    "plain_mc": (basic.plain_mc, {}, None),
    "antithetic": (basic.antithetic, {}, None),
    "control_variate": (control_variates.control_variate, {}, None),
    "importance_ce": (importance.importance, {"how": "ce"}, None),
    "importance_ghs": (importance.importance, {"how": "ghs"}, {"call_atm", "call_otm20", "asian_arith"}),
    "stratified_prop": (st.stratified, {}, None),
    "stratified_neyman": (st.stratified, {"alloc": "neyman"}, None),
    "latin_hypercube": (st.latin_hypercube, {}, None),
    "rqmc_standard": (qmc.qmc, {"construction": "standard"}, None),
    "rqmc_bridge": (qmc.qmc, {"construction": "brownian_bridge"}, None),
    "rqmc_pca": (qmc.qmc, {"construction": "pca"}, None),
    "moment_matching": (moment_matching.moment_matching, {}, None),
    "conditional_mc": (conditional.heston_conditional, {}, {"heston_call"}),
    "hermite_cv": (hermite_cv.hermite_cv, {}, None),
    "hermite_cv_learned": (hermite_cv.hermite_cv, {"learned": True}, None),
    "mlmc": (as_method("mlmc"), {}, {"heston_call"}),
    "mlqmc": (as_method("mlqmc"), {}, {"heston_call"}),
}


def applicable(problem_name: str) -> list[str]:
    return [k for k, (_, _, only) in METHODS.items() if only is None or problem_name in only]
