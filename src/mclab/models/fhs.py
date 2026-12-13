"""Filtered historical simulation: GJR-GARCH variance with bootstrapped standardized residuals."""

from mclab.models.garch import Garch


def FHS() -> Garch:  # noqa: N802 - factory named like the model
    """GJR-GARCH(1,1) by normal QMLE; the shape is the empirical distribution of its residuals."""
    return Garch(asym=True, dist="fhs")
