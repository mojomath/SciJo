# ===----------------------------------------------------------------------=== #
# SciJo: Integrate module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Integrate Module (`scijo.integrate`)
=======================================
Provides tools for numerical integration and quadrature. It includes adaptive
and non-adaptive methods for computing definite integrals, as well as
fixed-sample integration rules for discrete data.

Available Functions
-------------------
- `quad`        — General-purpose adaptive quadrature (Gauss-Kronrod).
- `quad_vec`    — Adaptive Gauss-Kronrod quadrature of array-valued
                  functions (finite, semi-infinite, and infinite ranges).
- `fixed_quad`  — Fixed-order Gauss-Legendre quadrature (no adaptivity).
- `dblquad`     — Double integral over a region bounded by functions of x.
- `tplquad`     — Triple integral over a region bounded by functions of x, y.
- `nquad`       — Integral of an N-variable function over a hyperrectangle.
- `trapezoid`   — Composite trapezoidal rule for discrete data.
- `simpson`     — Simpson's rule for discrete data.
- `romb`        — Romberg integration with Richardson extrapolation.
- `solve_ivp`   — Initial value problem solver: explicit `RK23`, `RK45`,
                  `DOP853` and implicit (stiff) `Radau`, `BDF`, with optional
                  analytic Jacobian and dense output (`OdeSolution`).

QAG Rule Constants (use as `qag_rule=` when `method="qag"`)
------------------------------------------------------------
- `QAG_GK15`    — 7-pt Gauss / 15-pt Kronrod
- `QAG_GK21`    — 10-pt Gauss / 21-pt Kronrod (default)
- `QAG_GK31`    — 15-pt Gauss / 31-pt Kronrod
- `QAG_GK41`    — 20-pt Gauss / 41-pt Kronrod
- `QAG_GK51`    — 25-pt Gauss / 51-pt Kronrod
- `QAG_GK61`    — 30-pt Gauss / 61-pt Kronrod

Examples
--------
    ```mojo
    import numojo as nm
    from scijo.integrate import quad, solve_ivp, QAG_GK61
    from scijo.prelude import *

    def integrand(x: Float64) -> Float64:
        return x * x

    var result = quad[f64](integrand, 0.0, 1.0)
    var result_hi = quad[f64, method="qag", qag_rule=QAG_GK61](integrand, 0.0, 1.0)

    def decay(t: Float64, y: nm.NDArray[f64]) raises -> nm.NDArray[f64]:
        return y * (-1.0)

    var ivp_result = solve_ivp[f64](decay, (0.0, 1.0), nm.fromstring[f64]("[1.0]"))
    ```
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from .fixed_quad import (
    dblquad,
    fixed_quad,
    nquad,
    tplquad,
)
from .fixed_sample import (
    cumulative_simpson,
    cumulative_trapezoid,
    romb,
    simpson,
    trapezoid,
)
from .ivp import solve_ivp
from .ode_utility import (
    OdeResult,
    OdeSolution,
)
from .quad_vec import (
    quad_vec,
    QuadVecResult,
)
from .quadrature import (
    QAG_GK15,
    QAG_GK21,
    QAG_GK31,
    QAG_GK41,
    QAG_GK51,
    QAG_GK61,
    quad,
)
