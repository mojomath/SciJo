# ===----------------------------------------------------------------------=== #
# SciJo: Optimize module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Optimize Module (`scijo.optimize`)
=====================================
Provides tools for numerical optimization and root-finding. It includes scalar
root-finding methods such as bisection, Newton-Raphson, and the secant method,
multi-dimensional root-finding via Newton's method, as well as scalar
minimization using Brent's method, golden section search, and bounded
minimization.

Available Functions
-------------------
- `root_scalar`       — Find a root of a scalar function.
- `newton`            — Newton-Raphson root-finding method (scalar).
- `bisect`            — Bisection root-finding method.
- `secant`            — Secant root-finding method.
- `brent`             — Brent root-finding method.
- `root`              — Find a root of a vector-valued function (multivariate Newton).
- `minimize_scalar`   — Minimize a scalar function.
- `minimize`          — Minimize a scalar-valued function of several variables (Nelder-Mead, BFGS, CG, Powell, L-BFGS-B).
- `least_squares`     — Nonlinear least squares (Levenberg-Marquardt).
- `curve_fit`         — Fit a parametric model to `(xdata, ydata)` data.

Examples
--------
    ```mojo
    from scijo import f64
    from scijo.optimize import root_scalar

    def f(x: Float64) -> Float64:
        return x * x - 2

    var root_result = root_scalar[f64, method="bisect"](f, bracket=(1.0, 2.0))
    ```
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from .curve_fit import curve_fit
from .least_squares import least_squares
from .min_scalar import (
    minimize_scalar,
    OptimizeResult,
)
from .minimize import minimize
from .minimize_options import (
    BFGSOptions,
    CGOptions,
    LBFGSBOptions,
    NelderMeadOptions,
    PowellOptions,
)
from .root import root
from .root_scalar import (
    bisect,
    brent,
    newton,
    root_scalar,
    secant,
)
from .utility import (
    LeastSquaresResult,
    OptimizeResultVector,
    RootResult,
    RootResultVector,
)
