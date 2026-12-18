"""Accuracy checks for EXP source values near edges and deep in the tail."""

import math
from decimal import Decimal, localcontext

from ahkab import time_functions


def reference(t, td1, tau1, td2, tau2):
    """Evaluate the unit-amplitude EXP source at high precision."""
    with localcontext() as ctx:
        ctx.prec = 80
        t, td1, tau1, td2, tau2 = map(Decimal, (t, td1, tau1, td2, tau2))
        if t < td1:
            return 0.0
        rise = 1 - ((td1 - t) / tau1).exp()
        fall = 0 if t < td2 else 1 - ((td2 - t) / tau2).exp()
        return float(rise - fall)


def test_preserves_tiny_rise():
    w = time_functions.exp(0, 1, 0, 1, 1, 2)
    t = 1e-18
    assert math.isclose(w(t), reference(t, 0, 1, 1, 2), rel_tol=1e-14)


def test_preserves_tail():
    w = time_functions.exp(0, 1, 0, 1, 1, 2)
    assert math.isclose(w(100), reference(100, 0, 1, 1, 2), rel_tol=1e-14)


def test_preserves_signed_near_crossing():
    t = 2.0 + 2**-50
    # Choose binary-exact times and constants so the first exponent is
    # exactly representable and the two exponents differ by only a few ulps.
    w = time_functions.exp(0, 1, 0, 2, 1, 1)
    assert math.isclose(w(t), reference(t, 0, 2, 1, 1), rel_tol=1e-14)


def test_preserves_ordinary_samples_and_offset():
    w = time_functions.exp(0.5, -0.5, 1, 2, 3, 4)
    assert w(None) == 0.5
    for t in [0, 1, 2, 3, 4, 10, 100]:
        assert math.isclose(w(t), 0.5 - reference(t, 1, 2, 3, 4),
                            rel_tol=1e-14)
